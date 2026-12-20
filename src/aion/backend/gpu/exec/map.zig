// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! Elementwise ops and casts (`Map` steps) on the GPU, through one kernel generator.
//!
//! A kernel is the op's expression over its operands, the dtypes, and how each
//! operand is read (`broadcast.Read`): straight, one element, a repeated suffix,
//! or through strides. The first dispatch of each such combination renders it
//! (`Kernel.render`) and the pipeline cache keeps it; the op math beyond WGSL
//! builtins lives in kernels/pointwise.wgsl.
//!
//! One element per invocation in workgroups of 64, grid-strided past the
//! dispatch limit. Do NOT widen the workgroup to chase decode latency: measured
//! 2026-08-19, 256 threads cut large elementwise throughput about 3x (350 GB/s to
//! 120 at 8192x8192) for no end-to-end decode gain. Small-shape launch overhead
//! goes by fusing these ops away, not by making each dispatch wider.

const std = @import("std");
const wgpu = @import("../wgpu.zig");
const context = @import("../context.zig");
const backend_mod = @import("../../backend.zig");
const types = @import("../../types.zig");
const broadcast = @import("../../broadcast.zig");
const executable = @import("../../../runtime/executable.zig");
const Wgsl = @import("../wgsl.zig").Wgsl;

const c = wgpu.c;
const Ctx = context.Ctx;
const Frame = @import("../frame.zig").Frame;
const ExecuteProgramError = backend_mod.ExecuteProgramError;
const MapOp = executable.MapOp;

const workgroup: u32 = 64;
const prelude = @embedFile("../kernels/pointwise.wgsl");

/// Mirrors the generated `Params` struct.
const Params = extern struct {
    n: u32,
    rank: u32,
    _pad: [2]u32 = .{ 0, 0 },
    /// Each operand's suffix length (`Read.suffix`).
    len: [4]u32 = @splat(1),
    /// The walk's dims, innermost first.
    dims: [8]u32 = @splat(1),
    /// Operand `k`'s strides at `[8k .. 8k + 8)`.
    strides: [24]u32 = @splat(0),
};

pub fn exec(ctx: Ctx, frame: *Frame, s: *const executable.StepMap) ExecuteProgramError!void {
    const hs = ctx.store;
    const out_meta = hs.meta(s.out) catch return error.ExecutionFailed;
    const ins = s.inputs();
    var metas: [3]@TypeOf(out_meta) = undefined;
    for (ins, 0..) |id, k| metas[k] = hs.meta(id) catch return error.ExecutionFailed;
    // Every operand is one device buffer; a tensor past the binding limit is
    // chunked, which these kernels do not address.
    if (out_meta.chunks != 1) return error.Unsupported;
    for (metas[0..ins.len]) |m| if (m.chunks != 1) return error.Unsupported;

    // The compiler's walk fits 32 bits, as the kernel's indices do.
    const walk = &s.walk;
    const n: u32 = @intCast(walk.elems());
    if (n == 0) return;

    var kernel: Kernel = .{ .op = s.op, .out = try storage(out_meta.dtype) };
    var params: Params = .{ .n = n, .rank = walk.rank, .dims = walk.dims };
    for (ins, 0..) |_, k| {
        kernel.in[k] = try storage(metas[k].dtype);
        kernel.read[k] = walk.read(k);
        switch (kernel.read[k]) {
            .suffix => |len| params.len[k] = len,
            .strided => params.strides[8 * k ..][0..8].* = walk.strides[k],
            .same, .scalar => {},
        }
    }

    var name_buf: [96]u8 = undefined;
    const built = try ctx.pipes.getGenerated(try kernel.name(&name_buf), "main", kernel);

    var bufs: [4]c.WGPUBuffer = undefined;
    var sizes: [4]u64 = undefined;
    var leases: [4]usize = undefined;
    for (ins, 0..) |id, k| {
        const d = hs.acquireConst(id) catch return error.ExecutionFailed;
        leases[k] = d.token;
        bufs[k] = ctx.devmem.bufferFor(d.handle).?;
        sizes[k] = d.len;
    }
    defer for (leases[0..ins.len]) |t| hs.releaseConst(t);
    const dout = hs.acquireMut(s.out) catch return error.ExecutionFailed;
    defer hs.releaseMut(dout.token);
    bufs[ins.len] = ctx.devmem.bufferFor(dout.handle).?;
    sizes[ins.len] = dout.len;
    for (sizes[0 .. ins.len + 1]) |len| if (!context.storageBindingFits(ctx, len)) return error.Unsupported;

    const groups = @max(1, @min(context.ceilDiv(n, workgroup), context.MAX_GROUPS_1D));
    try frame.recordCompute(built, bufs[0 .. ins.len + 1], sizes[0 .. ins.len + 1], std.mem.asBytes(&params), .{ groups, 1, 1 });
}

pub const Storage = enum { f32, f16, i32 };

pub fn storage(dtype: types.DType) ExecuteProgramError!Storage {
    return switch (dtype) {
        .f32 => .f32,
        .f16 => .f16,
        .i32 => .i32,
        else => error.Unsupported,
    };
}

/// One generated kernel: what it computes and how it reads each operand.
const Kernel = struct {
    op: MapOp,
    in: [3]Storage = undefined,
    read: [3]broadcast.Read = undefined,
    out: Storage,

    /// The cache key, also the name the profiler shows: `map_add_f32.f32_same.suffix`.
    fn name(self: Kernel, buf: []u8) ExecuteProgramError![]const u8 {
        var w: std.Io.Writer = .fixed(buf);
        self.writeName(&w) catch return error.ExecutionFailed;
        return w.buffered();
    }

    fn writeName(self: Kernel, w: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (self.op) {
            .unary => |u| try w.print("map_{t}", .{u}),
            .binary => |b| try w.print("map_{t}", .{b}),
            .gate => |g| try w.print("map_gate_{t}", .{g}),
            .where => try w.writeAll("map_where"),
            .cast => try w.writeAll("map_cast"),
        }
        const ins = self.op.arity();
        for (self.in[0..ins], 0..) |s, k| try w.print("{s}{t}", .{ if (k == 0) "_" else ".", s });
        try w.print("_{t}", .{self.out});
        for (self.read[0..ins], 0..) |r, k| try w.print("{s}{t}", .{ if (k == 0) "_" else ".", r });
    }

    /// The kernel's WGSL. `allocator` owns the result.
    pub fn render(self: Kernel, allocator: std.mem.Allocator) ![]const u8 {
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        var w = Wgsl.init(arena_state.allocator());
        const ins = self.op.arity();
        var half = self.out == .f16;
        for (self.in[0..ins]) |s| half = half or s == .f16;
        if (half) w.lit("enable f16;");
        w.lit(
            \\struct Params {
            \\  n: u32, rank: u32, _p0: u32, _p1: u32,
            \\  len: vec4<u32>,
            \\  dims: array<vec4<u32>, 2>,
            \\  strides: array<vec4<u32>, 6>,
            \\};
        );
        for (self.in[0..ins], 0..) |s, k| w.line("@group(0) @binding({d}) var<storage, read> x{d}: array<{t}>;", .{ k, k, s });
        w.line("@group(0) @binding({d}) var<storage, read_write> y: array<{t}>;", .{ ins, self.out });
        w.line("@group(0) @binding({d}) var<uniform> p: Params;", .{ins + 1});
        w.lit(prelude);

        for (self.read[0..ins]) |r| if (r == .strided) {
            w.lit(
                \\// Element `i`'s offset in operand `k`, through the dims (innermost
                \\// first) and its strides.
                \\fn at(i: u32, k: u32) -> u32 {
                \\  var rem = i;
                \\  var off = 0u;
                \\  for (var d = 0u; d < p.rank; d++) {
                \\    let dim = p.dims[d / 4u][d % 4u];
                \\    off += (rem % dim) * p.strides[2u * k + d / 4u][d % 4u];
                \\    rem /= dim;
                \\  }
                \\  return off;
                \\}
            );
            break;
        };

        w.lit("@compute @workgroup_size(64)");
        w.open("fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>)", .{});
        w.lit("let step = nwg.x * 64u;");
        w.open("for (var i = g.x; i < p.n; i += step)", .{});
        for (self.read[0..ins], 0..) |r, k| {
            const lane = "xyzw"[k];
            const at = switch (r) {
                .same => "i",
                .scalar => "0u",
                .suffix => w.fmt("i % p.len.{c}", .{lane}),
                .strided => w.fmt("at(i, {d}u)", .{k}),
            };
            w.line("let v{d} = {s}(x{d}[{s}]);", .{ k, math(self.in[k]), k, at });
        }
        w.line("y[i] = {t}({s});", .{ self.out, self.expr(&w) });
        w.close();
        w.close();
        return allocator.dupe(u8, w.finish());
    }

    /// The op over the loaded operands `v0`, `v1`, `v2`.
    fn expr(self: Kernel, w: *Wgsl) []const u8 {
        return switch (self.op) {
            .unary => |u| unary(w, u, "v0"),
            .gate => |act| w.fmt("{s} * v1", .{unary(w, act, "v0")}),
            .where => "select(v2, v1, v0 != 0)",
            // WGSL's float-to-int conversion clamps; its round() is half-to-even,
            // so half away from zero is written out, as the CPU rounds.
            .cast => if (self.out == .i32 and self.in[0] != .i32) "sign(v0) * floor(abs(v0) + 0.5)" else "v0",
            .binary => |b| switch (b) {
                .add => "v0 + v1",
                .sub => "v0 - v1",
                .mul => "v0 * v1",
                // Integer division truncates, and is zero by zero.
                .div => if (self.in[0] == .i32) "select(v0 / v1, 0, v1 == 0)" else "v0 / v1",
                .max => "max(v0, v1)",
                .min => "min(v0, v1)",
                .eq => "select(0, 1, v0 == v1)",
                .ne => "select(0, 1, v0 != v1)",
                .lt => "select(0, 1, v0 < v1)",
                .gt => "select(0, 1, v0 > v1)",
                .le => "select(0, 1, v0 <= v1)",
                .ge => "select(0, 1, v0 >= v1)",
            },
        };
    }
};

fn unary(w: *Wgsl, op: types.UnaryOp, v: []const u8) []const u8 {
    return switch (op) {
        .relu => w.fmt("max({s}, 0.0)", .{v}),
        .gelu => w.fmt("geluApprox({s})", .{v}),
        .silu => w.fmt("{s} * sigmoidApprox({s})", .{ v, v }),
        .sigmoid => w.fmt("sigmoidApprox({s})", .{v}),
        .tanh => w.fmt("tanhApprox({s})", .{v}),
        inline .sqrt, .log, .exp, .abs, .sin, .cos => |f| w.fmt(@tagName(f) ++ "({s})", .{v}),
    };
}

/// The WGSL type a stored element is computed in.
fn math(s: Storage) []const u8 {
    return switch (s) {
        .f32, .f16 => "f32",
        .i32 => "i32",
    };
}

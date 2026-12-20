// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! Reductions (`Reduce` steps) on the GPU, through one kernel generator.
//!
//! The input is `[outer, len, inner]` and the output `[outer, inner]`. A kernel is
//! the op (how two partials combine and what reducing nothing gives), the storage
//! dtypes, and one of three shapes of work:
//!   - `row` (`inner = 1`): one 256-thread workgroup per output folds its
//!     contiguous run, then a tree in workgroup memory;
//!   - `column` (`inner > 1`): one thread per output walks its strided run;
//!     adjacent threads read adjacent elements;
//!   - `partial`: many workgroups each fold a grid-strided slice of one long run
//!     into a partial, which a `row` kernel then folds. A single workgroup striding
//!     megabytes runs at about 1% of memory bandwidth (measured 5 GB/s on an RTX
//!     4080).
//!
//! Floats accumulate in f32, i32 in i32, as on the CPU; partials are never rounded
//! to the data's dtype.

const std = @import("std");
const wgpu = @import("../wgpu.zig");
const context = @import("../context.zig");
const backend_mod = @import("../../backend.zig");
const types = @import("../../types.zig");
const executable = @import("../../../runtime/executable.zig");
const map = @import("map.zig");
const rowwise = @import("rowwise.zig");
const Wgsl = @import("../wgsl.zig").Wgsl;

const c = wgpu.c;
const Ctx = context.Ctx;
const Frame = @import("../frame.zig").Frame;
const ExecuteProgramError = backend_mod.ExecuteProgramError;
const ReduceOp = types.ReduceOp;
const Storage = map.Storage;

/// Mirrors the generated `Params` struct. `count` is what a mean divides by: the
/// reduced length, which a fold over partials no longer sees.
const Params = extern struct { outer: u32, len: u32, inner: u32, count: u32 };

/// Each `partial` thread should fold a few dozen elements; below about two
/// workgroups of work a single `row` workgroup wins on dispatch overhead.
const per_thread: u32 = 32;
const max_partials: u32 = 1024;

pub fn exec(ctx: Ctx, frame: *Frame, s: *const executable.StepReduce) ExecuteProgramError!void {
    const hs = ctx.store;
    const a_meta = hs.meta(s.a) catch return error.ExecutionFailed;
    const out_meta = hs.meta(s.out) catch return error.ExecutionFailed;
    if (a_meta.chunks != 1 or out_meta.chunks != 1) return error.Unsupported;
    const data = try map.storage(a_meta.dtype);
    const acc: Storage = if (data == .i32) .i32 else .f32;

    const da = hs.acquireConst(s.a) catch return error.ExecutionFailed;
    defer hs.releaseConst(da.token);
    const dout = hs.acquireMut(s.out) catch return error.ExecutionFailed;
    defer hs.releaseMut(dout.token);
    if (!context.storageBindingFits(ctx, da.len)) return error.Unsupported;
    const x = ctx.devmem.bufferFor(da.handle).?;
    const y = ctx.devmem.bufferFor(dout.handle).?;

    const outputs = s.outer * s.inner;
    const params: Params = .{ .outer = s.outer, .len = s.len, .inner = s.inner, .count = s.len };
    if (s.inner > 1) {
        const groups = @min(context.ceilDiv(outputs, 64), context.MAX_GROUPS_1D);
        return record(ctx, frame, .{ .op = s.op, .shape = .column, .in = data, .out = data }, .{ x, y }, .{ da.len, dout.len }, params, .{ groups, 1, 1 });
    }
    const groups = @min(context.ceilDiv(s.len, 256 * per_thread), max_partials);
    if (outputs > 1 or groups <= 2) {
        return record(ctx, frame, .{ .op = s.op, .shape = .row, .in = data, .out = data }, .{ x, y }, .{ da.len, dout.len }, params, try rowwise.rowGrid(s.outer));
    }
    const partials_len = @as(u64, groups) * 4;
    const partials = try ctx.scratch.ensure(ctx.gpu, partials_len);
    try record(ctx, frame, .{ .op = s.op, .shape = .partial, .in = data, .out = acc }, .{ x, partials }, .{ da.len, partials_len }, params, .{ groups, 1, 1 });
    const fold: Params = .{ .outer = 1, .len = groups, .inner = 1, .count = s.len };
    try record(ctx, frame, .{ .op = s.op, .shape = .row, .in = acc, .out = data }, .{ partials, y }, .{ partials_len, dout.len }, fold, .{ 1, 1, 1 });
}

fn record(ctx: Ctx, frame: *Frame, kernel: Kernel, bufs: [2]c.WGPUBuffer, sizes: [2]u64, params: Params, grid: [3]u32) ExecuteProgramError!void {
    var name_buf: [64]u8 = undefined;
    const built = try ctx.pipes.getGenerated(try kernel.name(&name_buf), "main", kernel);
    try frame.recordCompute(built, &bufs, &sizes, std.mem.asBytes(&params), grid);
}

const Shape = enum { row, column, partial };

/// One generated kernel. `partial` writes unfinished partials in the accumulator's
/// dtype; the others finish (a mean divides) and store in `out`.
const Kernel = struct {
    op: ReduceOp,
    shape: Shape,
    in: Storage,
    out: Storage,

    /// The cache key, also the name the profiler shows: `reduce_max_row_f16.f16`.
    fn name(self: Kernel, buf: []u8) ExecuteProgramError![]const u8 {
        return std.fmt.bufPrint(buf, "reduce_{t}_{t}_{t}.{t}", .{ self.op, self.shape, self.in, self.out }) catch error.ExecutionFailed;
    }

    /// The kernel's WGSL. `allocator` owns the result.
    pub fn render(self: Kernel, allocator: std.mem.Allocator) ![]const u8 {
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        var w = Wgsl.init(arena_state.allocator());
        const acc = if (self.in == .i32) "i32" else "f32";
        if (self.in == .f16 or self.out == .f16) w.lit("enable f16;");
        w.lit("struct Params { outer: u32, len: u32, inner: u32, count: u32 };");
        w.line("@group(0) @binding(0) var<storage, read> x: array<{t}>;", .{self.in});
        w.line("@group(0) @binding(1) var<storage, read_write> y: array<{t}>;", .{self.out});
        w.lit("@group(0) @binding(2) var<uniform> p: Params;");
        w.line("fn combine(a: {s}, b: {s}) -> {s} {{ return {s}; }}", .{ acc, acc, acc, self.combine() });
        w.line("fn load(i: u32) -> {s} {{ return {s}(x[i]); }}", .{ acc, acc });
        w.line("fn finish(a: {s}) -> {t} {{ return {t}({s}); }}", .{ acc, self.out, self.out, if (self.op == .mean) "a / f32(p.count)" else "a" });
        const start = self.identity();
        switch (self.shape) {
            .column => {
                w.lit("@compute @workgroup_size(64)");
                w.open("fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>)", .{});
                w.open("for (var o = g.x; o < p.outer * p.inner; o += nwg.x * 64u)", .{});
                w.lit("let base = (o / p.inner) * p.len * p.inner + o % p.inner;");
                w.line("var acc = {s};", .{start});
                w.lit("for (var i = 0u; i < p.len; i++) { acc = combine(acc, load(base + i * p.inner)); }");
                w.lit("y[o] = finish(acc);");
                w.close();
                w.close();
            },
            .row, .partial => {
                w.line("var<workgroup> part: array<{s}, 256>;", .{acc});
                w.lit("@compute @workgroup_size(256)");
                w.open("fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32, @builtin(num_workgroups) nwg: vec3<u32>)", .{});
                w.line("var acc = {s};", .{start});
                if (self.shape == .row) {
                    w.lit("// Rows past the per-dimension group limit spill into grid y.");
                    w.lit("let row = wid.x + wid.y * nwg.x;");
                    w.lit("if (row >= p.outer) { return; }");
                    w.lit("for (var i = lid; i < p.len; i += 256u) { acc = combine(acc, load(row * p.len + i)); }");
                } else {
                    w.lit("for (var i = wid.x * 256u + lid; i < p.len; i += nwg.x * 256u) { acc = combine(acc, load(i)); }");
                }
                w.lit("part[lid] = acc;");
                w.lit("workgroupBarrier();");
                w.open("for (var s = 128u; s > 0u; s >>= 1u)", .{});
                w.lit("if (lid < s) { part[lid] = combine(part[lid], part[lid + s]); }");
                w.lit("workgroupBarrier();");
                w.close();
                w.line("if (lid == 0u) {{ {s}; }}", .{if (self.shape == .row) "y[row] = finish(part[0])" else "y[wid.x] = part[0]"});
                w.close();
            },
        }
        return allocator.dupe(u8, w.finish());
    }

    fn combine(self: Kernel) []const u8 {
        return switch (self.op) {
            // i32 addition wraps in WGSL, as on the CPU.
            .sum, .mean => "a + b",
            .max => "max(a, b)",
            .min => "min(a, b)",
        };
    }

    /// The result of reducing nothing, which every partial starts from.
    fn identity(self: Kernel) []const u8 {
        const int = self.in == .i32;
        return switch (self.op) {
            .sum, .mean => if (int) "0i" else "0.0",
            .max => if (int) "(-2147483647i - 1i)" else "bitcast<f32>(0xff800000u)",
            .min => if (int) "2147483647i" else "bitcast<f32>(0x7f800000u)",
        };
    }
};

// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
//! View materializations + concat for the GPU backend. Every tensor is one packed
//! row-major buffer, so most of these are contiguous copies:
//!   - ReshapeScalar: packed row-major order is invariant under reshape — ONE
//!     whole-buffer copy.
//!   - ConcatScalar: contiguous [axis-block * inner] runs land at strided
//!     offsets in the output — one `strided_copy_u32` dispatch per input
//!     (encoder copies when there are only a few runs).
//!   - View (slices, permutations, padding): a generated kernel pulls each dst
//!     element from its strided src offset (`execView`).
//! Copy-like paths address 4-byte words. Narrow scalar layouts use a word view
//! of the innermost axis when logical extents and view offsets preserve word
//! alignment; the bits themselves are never converted.

const std = @import("std");
const wgpu = @import("../wgpu.zig");
const pipelines = @import("../pipelines.zig");
const context = @import("../context.zig");
const backend_mod = @import("../../backend.zig");
const types = @import("../../types.zig");
const executable = @import("../../../runtime/executable.zig");
const device_store = @import("../../../runtime/device_store.zig");
const Wgsl = @import("../wgsl.zig").Wgsl;

const c = wgpu.c;
const Ctx = context.Ctx;
const Frame = @import("../frame.zig").Frame;
const ExecuteProgramError = backend_mod.ExecuteProgramError;
const KernelDesc = pipelines.KernelDesc;

const view_kernel: KernelDesc = .{ .name = "view", .wgsl = @embedFile("../kernels/view.wgsl") };
/// Element-addressed twins, for f16 layouts with no word view (see view_f16.wgsl).
const view_f16_kernel: KernelDesc = .{ .name = "view_f16", .wgsl = @embedFile("../kernels/view_f16.wgsl") };

/// Must match @workgroup_size in the view shaders. Stays at 64: unlike the tiny
/// pointwise ops (see exec/map.zig) a view copy moves real
/// bytes -- a fused-projection slice is ~48 KiB -- so it wants MORE workgroups, not
/// fewer. Measured: widening these to 256 cost 0.7 ms/token.
const WG_1D: u32 = 64;
const MAX_RANK: usize = 8;

/// Field order matches `struct Params` in view.wgsl (arrays are vec4-packed).
const GatherParams = extern struct {
    total: u32,
    rank: u32,
    base: u32,
    src_base: u32 = 0,
    dshape: [8]u32,
    sstride: [8]u32,
};

fn groups1D(n: u32) u32 {
    return @max(1, @min(context.ceilDiv(n, WG_1D), context.MAX_GROUPS_1D));
}

/// Small contiguous copies stay in the open compute pass. Ending a pass for a
/// few KiB activation copy costs more than moving the data; large transfers keep
/// using the hardware copy path.
fn recordContiguousCopy(ctx: Ctx, frame: *Frame, src: c.WGPUBuffer, src_off: u64, dst: c.WGPUBuffer, dst_off: u64, bytes: u64) ExecuteProgramError!void {
    const COMPUTE_COPY_MAX_BYTES: u64 = 1024 * 1024;
    if (bytes > COMPUTE_COPY_MAX_BYTES) {
        frame.recordCopy(src, src_off, dst, dst_off, bytes);
        return;
    }
    if (bytes % 4 != 0 or src_off % 4 != 0 or dst_off % 4 != 0) return error.Unsupported;
    const words = std.math.cast(u32, bytes / 4) orelse return error.Unsupported;
    var params: GatherParams = .{
        .total = words,
        .rank = 1,
        .base = std.math.cast(u32, dst_off / 4) orelse return error.Unsupported,
        .src_base = std.math.cast(u32, src_off / 4) orelse return error.Unsupported,
        .dshape = @splat(1),
        .sstride = @splat(0),
    };
    params.dshape[0] = words;
    params.sstride[0] = words;
    const built = try ctx.pipes.get(view_kernel, "strided_copy_u32");
    const bufs = [_]c.WGPUBuffer{ src, dst };
    const sizes = [_]u64{ src_off + bytes, dst_off + bytes };
    try frame.recordCompute(built, &bufs, &sizes, std.mem.asBytes(&params), .{ groups1D(words), 1, 1 });
}

fn scalarBytes(dt: types.DType) ?usize {
    return switch (dt) {
        .f32, .i32 => 4,
        .f16 => 2,
        .i8 => 1,
        else => null,
    };
}

fn elementsPerWord(dt: types.DType) ?usize {
    const elem = scalarBytes(dt) orelse return null;
    if (elem == 0 or 4 % elem != 0) return null;
    return 4 / elem;
}

const Packed = struct {
    buf: device_store.Chunk,
    elems: usize,
};

/// Acquire tensor `id`'s one buffer (by its dtype's scalar size). A tensor past the
/// binding limit is chunked, which these copies do not address.
fn acquirePacked(ctx: Ctx, id: executable.TensorId, comptime mut: bool) ExecuteProgramError!Packed {
    const hs = ctx.store;
    const meta = hs.meta(id) catch return error.ExecutionFailed;
    if (scalarBytes(meta.dtype) == null or meta.chunks != 1) return error.Unsupported;
    var n: usize = 1;
    for (meta.shape) |d| n *= d;
    const t = if (mut)
        ctx.store.acquireMut(id) catch return error.ExecutionFailed
    else
        ctx.store.acquireConst(id) catch return error.ExecutionFailed;
    errdefer if (mut) hs.releaseMut(t.token) else hs.releaseConst(t.token);
    if (!context.storageBindingFits(ctx, t.len)) return error.Unsupported;
    return .{ .buf = t, .elems = n };
}

// ---- Reshape --------------------------------------------------------------------

/// Packed src -> packed dst with identical scalar content: reshape preserves packed
/// row-major order, so it is one raw buffer copy (any 4-byte-aligned size).
pub fn execPackedCopy(ctx: Ctx, frame: *Frame, dst: executable.TensorId, src: executable.TensorId) ExecuteProgramError!void {
    const hs = ctx.store;
    const dst_meta = hs.meta(dst) catch return error.ExecutionFailed;
    const src_meta = hs.meta(src) catch return error.ExecutionFailed;
    if (dst_meta.dtype != src_meta.dtype) return error.Unsupported;

    const dsrc = try acquirePacked(ctx, src, false);
    defer hs.releaseConst(dsrc.buf.token);
    const ddst = try acquirePacked(ctx, dst, true);
    defer hs.releaseMut(ddst.buf.token);

    if (dsrc.elems != ddst.elems) return error.Unsupported;
    const bytes = dsrc.elems * scalarBytes(src_meta.dtype).?;
    if (bytes % 4 != 0) return error.Unsupported; // copy granularity
    if (bytes > dsrc.buf.len or bytes > ddst.buf.len) return error.ExecutionFailed;
    try recordContiguousCopy(ctx, frame, ctx.devmem.bufferFor(dsrc.buf.handle).?, 0, ctx.devmem.bufferFor(ddst.buf.handle).?, 0, bytes);
}

// ---- Concat --------------------------------------------------------------------

pub fn execConcat(ctx: Ctx, frame: *Frame, s: executable.StepConcatScalar) ExecuteProgramError!void {
    const hs = ctx.store;
    const out_meta = hs.meta(s.out) catch return error.ExecutionFailed;
    const elem = scalarBytes(out_meta.dtype) orelse return error.Unsupported;
    if (elem != 4 and elem != 2) return error.Unsupported;
    const rank: usize = @as(usize, out_meta.rank);
    if (s.axis >= rank) return error.Unsupported;

    var outer: usize = 1;
    var d: usize = 0;
    while (d < s.axis) : (d += 1) outer *= out_meta.shape[d];
    var inner: usize = 1;
    d = s.axis + 1;
    while (d < rank) : (d += 1) inner *= out_meta.shape[d];
    const out_axis = out_meta.shape[s.axis];

    // Large-`outer` concats take the strided-copy kernel below, so the only
    // encoder copies recorded are the small-outer cases — no copy-count cap.
    const n_inputs: usize = @intCast(s.input_count);

    // Validate the complete operation before recording work. f16 inputs can
    // meet at opposite halves of one destination word, so discovering an
    // invalid later input after earlier dispatches were recorded is especially
    // undesirable.
    var expected_axis: usize = 0;
    var validate_i: usize = 0;
    while (validate_i < n_inputs) : (validate_i += 1) {
        const in_meta = hs.meta(s.inputs[validate_i]) catch return error.ExecutionFailed;
        if (in_meta.dtype != out_meta.dtype or @as(usize, in_meta.rank) != rank) return error.Unsupported;
        var validate_d: usize = 0;
        while (validate_d < rank) : (validate_d += 1) {
            if (validate_d != s.axis and in_meta.shape[validate_d] != out_meta.shape[validate_d]) return error.Unsupported;
        }
        expected_axis = std.math.add(usize, expected_axis, in_meta.shape[s.axis]) catch return error.Unsupported;
    }
    if (expected_axis != out_axis) return error.ExecutionFailed;

    const ddst = try acquirePacked(ctx, s.out, true);
    defer hs.releaseMut(ddst.buf.token);
    const dst_buf = ctx.devmem.bufferFor(ddst.buf.handle).?;

    // Past a handful of runs per input, encoder-copy overhead (~1 µs each)
    // dwarfs the data movement — switch to one strided-copy dispatch per input.
    const KERNEL_MIN_RUNS: usize = 8;

    var prefix: usize = 0;
    var i: usize = 0;
    while (i < n_inputs) : (i += 1) {
        const in_id = s.inputs[i];
        const in_meta = hs.meta(in_id) catch return error.ExecutionFailed;
        if (in_meta.dtype != out_meta.dtype or @as(usize, in_meta.rank) != rank) return error.Unsupported;
        const ax_i = in_meta.shape[s.axis];

        const dsrc = try acquirePacked(ctx, in_id, false);
        defer hs.releaseConst(dsrc.buf.token);
        if (dsrc.elems < outer * ax_i * inner) return error.ExecutionFailed;
        const src_buf = ctx.devmem.bufferFor(dsrc.buf.handle).?;

        const run_elems = ax_i * inner;
        const dst_base = prefix * inner;
        if (elem == 2) {
            // Element-addressed: adjacent inputs may meet inside one u32 word.
            const total = std.math.cast(u32, outer * run_elems) orelse return error.Unsupported;
            if ((outer - 1) * out_axis * inner + dst_base + run_elems > ddst.elems) return error.ExecutionFailed;
            var params: GatherParams = .{
                .total = total,
                .rank = 1,
                .base = std.math.cast(u32, dst_base) orelse return error.Unsupported,
                .dshape = @splat(1),
                .sstride = @splat(0),
            };
            params.dshape[0] = std.math.cast(u32, run_elems) orelse return error.Unsupported;
            params.sstride[0] = std.math.cast(u32, out_axis * inner) orelse return error.Unsupported;
            const built = try ctx.pipes.get(view_f16_kernel, "strided_copy_f16");
            const bufs = [_]c.WGPUBuffer{ src_buf, dst_buf };
            const sizes = [_]u64{ dsrc.buf.len, ddst.buf.len };
            try frame.recordCompute(built, &bufs, &sizes, std.mem.asBytes(&params), .{ groups1D(total), 1, 1 });
        } else if (outer > KERNEL_MIN_RUNS) {
            const total = std.math.cast(u32, outer * run_elems) orelse return error.Unsupported;
            if ((outer - 1) * out_axis * inner + dst_base + run_elems > ddst.elems) return error.ExecutionFailed;
            var params: GatherParams = .{
                .total = total,
                .rank = 1,
                .base = std.math.cast(u32, dst_base) orelse return error.Unsupported,
                .dshape = @splat(1),
                .sstride = @splat(0),
            };
            params.dshape[0] = std.math.cast(u32, run_elems) orelse return error.Unsupported;
            params.sstride[0] = std.math.cast(u32, out_axis * inner) orelse return error.Unsupported;
            const built = try ctx.pipes.get(view_kernel, "strided_copy_u32");
            const bufs = [_]c.WGPUBuffer{ src_buf, dst_buf };
            const sizes = [_]u64{ dsrc.buf.len, ddst.buf.len };
            try frame.recordCompute(built, &bufs, &sizes, std.mem.asBytes(&params), .{ groups1D(total), 1, 1 });
        } else {
            const block_bytes = run_elems * elem;
            var o: usize = 0;
            while (o < outer) : (o += 1) {
                const src_off = o * block_bytes;
                const dst_off = (o * out_axis + prefix) * inner * elem;
                if (dst_off + block_bytes > ddst.buf.len) return error.ExecutionFailed;
                try recordContiguousCopy(ctx, frame, src_buf, src_off, dst_buf, dst_off, block_bytes);
            }
        }
        prefix += ax_i;
    }
    if (prefix != out_axis) return error.ExecutionFailed;
}

// ---- View: slices, permutations, padding ------------------------------------------

/// Field order matches the generated `Params`; arrays are vec4-packed.
const ViewParams = extern struct {
    total: u32,
    rank: u32,
    base: u32,
    _pad: u32 = 0,
    dims: [8]u32,
    stride: [8]u32,
    before: [8]u32,
    extent: [8]u32,
};

/// Each dst element pulls from its strided src offset (padding reads zero or a
/// reflected coordinate). A narrower scalar moves as 4-byte words when the
/// innermost axis is read whole, in place and word-aligned; an f16 that is not
/// moves per element, which `shader-f16` addresses.
pub fn execView(ctx: Ctx, frame: *Frame, s: *const executable.StepView) ExecuteProgramError!void {
    const hs = ctx.store;
    const meta = hs.meta(s.src) catch return error.ExecutionFailed;
    const per_word = elementsPerWord(meta.dtype) orelse return error.Unsupported;
    const total = s.elems();
    if (total == 0) return;

    const r: usize = s.rank;
    var params: ViewParams = .{ .total = @intCast(total), .rank = s.rank, .base = s.base, .dims = s.dims, .stride = s.stride, .before = s.before, .extent = s.extent };
    var kernel: ViewKernel = .{ .elem = .word, .pad = .none };
    for (0..r) |d| if (s.padded(d)) {
        kernel.pad = if (s.pad == .zero) .zero else .reflect;
    };
    if (per_word > 1) {
        const l = r - 1;
        var words = s.stride[l] == 1 and !s.padded(l) and s.dims[l] % per_word == 0 and s.base % per_word == 0;
        for (s.stride[0..l]) |st| words = words and st % per_word == 0;
        if (words) {
            params.total /= @intCast(per_word);
            params.base /= @intCast(per_word);
            params.dims[l] /= @intCast(per_word);
            params.extent[l] /= @intCast(per_word);
            for (params.stride[0..l]) |*st| st.* /= @intCast(per_word);
        } else if (meta.dtype == .f16) {
            kernel.elem = .f16;
        } else return error.Unsupported;
    }

    const dsrc = try acquirePacked(ctx, s.src, false);
    defer hs.releaseConst(dsrc.buf.token);
    const ddst = try acquirePacked(ctx, s.dst, true);
    defer hs.releaseMut(ddst.buf.token);
    if (ddst.elems < total) return error.ExecutionFailed;

    var name_buf: [32]u8 = undefined;
    const name = std.fmt.bufPrint(&name_buf, "view_{t}_{t}", .{ kernel.elem, kernel.pad }) catch return error.ExecutionFailed;
    const built = try ctx.pipes.getGenerated(name, "main", kernel);
    const bufs = [_]c.WGPUBuffer{ ctx.devmem.bufferFor(dsrc.buf.handle).?, ctx.devmem.bufferFor(ddst.buf.handle).? };
    const sizes = [_]u64{ dsrc.buf.len, ddst.buf.len };
    try frame.recordCompute(built, &bufs, &sizes, std.mem.asBytes(&params), .{ groups1D(params.total), 1, 1 });
}

/// One generated view kernel: what an element is, and how padding reads.
const ViewKernel = struct {
    elem: enum { word, f16 },
    pad: enum { none, zero, reflect },

    pub fn render(self: ViewKernel, allocator: std.mem.Allocator) ![]const u8 {
        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        var w = Wgsl.init(arena_state.allocator());
        const T = if (self.elem == .f16) "f16" else "u32";
        if (self.elem == .f16) w.lit("enable f16;");
        w.lit(
            \\struct Params {
            \\  total: u32, rank: u32, base: u32, _p: u32,
            \\  dims: array<vec4<u32>, 2>,
            \\  stride: array<vec4<u32>, 2>,
            \\  before: array<vec4<u32>, 2>,
            \\  extent: array<vec4<u32>, 2>,
            \\};
        );
        w.line("@group(0) @binding(0) var<storage, read> x: array<{s}>;", .{T});
        w.line("@group(0) @binding(1) var<storage, read_write> o: array<{s}>;", .{T});
        w.lit("@group(0) @binding(2) var<uniform> p: Params;");
        w.lit("@compute @workgroup_size(64)");
        w.open("fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>)", .{});
        w.open("for (var i = g.x; i < p.total; i += nwg.x * 64u)", .{});
        w.lit("var rem = i;");
        w.lit("var at = p.base;");
        if (self.pad == .zero) w.lit("var inside = true;");
        w.lit("// Innermost axis first.");
        w.open("for (var d = p.rank; d > 0u; d--)", .{});
        w.lit("let q = (d - 1u) / 4u;");
        w.lit("let l = (d - 1u) % 4u;");
        w.lit("let dim = p.dims[q][l];");
        switch (self.pad) {
            .none => w.lit("at += (rem % dim) * p.stride[q][l];"),
            .zero, .reflect => {
                w.lit("var c = i32(rem % dim) - i32(p.before[q][l]);");
                w.lit("let e = i32(p.extent[q][l]);");
                if (self.pad == .zero) {
                    w.lit("inside = inside && c >= 0 && c < e;");
                } else {
                    w.lit("// Mirrored at the edge without repeating it.");
                    w.lit("c = abs(c);");
                    w.lit("if (c >= e) { c = 2 * (e - 1) - c; }");
                }
                w.lit("at += u32(c) * p.stride[q][l];");
            },
        }
        w.lit("rem /= dim;");
        w.close();
        if (self.pad == .zero) {
            w.line("if (inside) {{ o[i] = x[at]; }} else {{ o[i] = {s}(0); }}", .{T});
        } else {
            w.lit("o[i] = x[at];");
        }
        w.close();
        w.close();
        return allocator.dupe(u8, w.finish());
    }
};

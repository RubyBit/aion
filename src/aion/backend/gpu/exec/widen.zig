// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
//! Two f16 operands as f32, for the matrix kernels: a tile loads only its own
//! element type, and f16 tiles accumulate too coarsely (see `attention_mx.zig`).

const std = @import("std");
const wgpu = @import("../wgpu.zig");
const pipelines = @import("../pipelines.zig");
const context = @import("../context.zig");
const backend_mod = @import("../../backend.zig");

const c = wgpu.c;
const Frame = @import("../frame.zig").Frame;

const kernel: pipelines.KernelDesc = .{ .name = "widen_f16", .wgsl = @embedFile("../kernels/widen_f16.wgsl") };
/// Invocations per workgroup (`WG` in the shader).
const WG: u64 = 256;
/// Field order matches `struct Params` in widen_f16.wgsl.
const Params = extern struct { a_words: u32, b_words: u32, _p0: u32 = 0, _p1: u32 = 0 };

/// Both operands in one f32 buffer: the first from element 0, the second from `b_off`.
pub const Wide = struct { buffer: c.WGPUBuffer, bytes: u64, b_off: u32 };

/// Record widening the f16 buffers `a` and `b`, `sizes` bytes long, into `ctx.scratch`.
pub fn record(ctx: context.Ctx, frame: *Frame, a: c.WGPUBuffer, b: c.WGPUBuffer, sizes: [2]u64) backend_mod.ExecuteProgramError!Wide {
    const a_words = std.math.divCeil(u64, sizes[0], 4) catch unreachable;
    const b_words = std.math.divCeil(u64, sizes[1], 4) catch unreachable;
    const bytes = (a_words + b_words) * 2 * @sizeOf(f32);
    if (!context.storageBindingFits(ctx, bytes)) return error.Unsupported;
    const buffer = ctx.scratch.ensure(ctx.gpu, bytes) catch return error.ExecutionFailed;
    const groups = std.math.divCeil(u64, a_words + b_words, WG) catch unreachable;
    const gx = @min(groups, context.MAX_GROUPS_PER_DIM);
    const params: Params = .{ .a_words = @intCast(a_words), .b_words = @intCast(b_words) };
    try frame.recordCompute(try ctx.pipes.get(kernel, "widen"), &.{ a, b, buffer }, &.{ sizes[0], sizes[1], bytes }, std.mem.asBytes(&params), .{
        @intCast(gx),
        @intCast(std.math.divCeil(u64, groups, gx) catch unreachable),
        1,
    });
    return .{ .buffer = buffer, .bytes = bytes, .b_off = @intCast(2 * a_words) };
}

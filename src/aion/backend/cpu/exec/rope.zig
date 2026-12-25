// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");
const backend_mod = @import("../../backend.zig");
const types = @import("../../types.zig");
const thread_pool = @import("../../../runtime/thread_pool.zig");
const tensor_store = @import("../../../runtime/tensor_store.zig");
const executable = @import("../../../runtime/executable.zig");
const exec_utils = @import("utils.zig");
const rope_k = @import("../kernels/rope.zig");

const BackendError = types.BackendError;
const ExecuteProgramError = backend_mod.ExecuteProgramError;

/// `x [B, T, H, D]` turned by `positions [B, T]`, split across the pool by position.
pub fn execRoPE1D(
    pool: ?*thread_pool.ThreadPool,
    thread_count: usize,
    s: executable.StepRoPE1D,
    store: tensor_store.TensorStore,
) ExecuteProgramError!void {
    const out_meta: tensor_store.TensorMeta = try store.meta(s.out);
    const x_meta: tensor_store.TensorMeta = try store.meta(s.x);
    const pos_meta: tensor_store.TensorMeta = try store.meta(s.positions);

    if (out_meta.rank != 4 or x_meta.rank != 4 or pos_meta.rank != 2) return BackendError.InvalidArgument;
    if (out_meta.dtype != x_meta.dtype) return BackendError.InvalidArgument;
    if (!(out_meta.dtype == .f16 or out_meta.dtype == .f32)) return BackendError.InvalidArgument;
    if (pos_meta.dtype != .i32) return BackendError.InvalidArgument;

    var d: usize = 0;
    while (d < 4) : (d += 1) {
        if (out_meta.shape[d] != x_meta.shape[d]) return BackendError.InvalidArgument;
    }

    if (pos_meta.shape[0] != out_meta.shape[0] or pos_meta.shape[1] != out_meta.shape[1]) return BackendError.InvalidArgument;

    if (!(s.base_frequency > 0.0) or !std.math.isFinite(s.base_frequency)) return BackendError.InvalidArgument;
    if (!(s.scale_factor > 0.0) or !std.math.isFinite(s.scale_factor)) return BackendError.InvalidArgument;
    if (!std.math.isFinite(s.rope_proportion) or s.rope_proportion < 0.0 or s.rope_proportion > 1.0) return BackendError.InvalidArgument;

    const head_dim: usize = out_meta.shape[3];

    const pairs_total: usize = head_dim / 2;
    const rope_pairs_f: f32 = @floor(s.rope_proportion * @as(f32, @floatFromInt(pairs_total)));
    const rope_pairs_i: i64 = @intFromFloat(rope_pairs_f);
    if (rope_pairs_i < 0) return BackendError.InvalidArgument;
    var rope_pairs: usize = @intCast(rope_pairs_i);
    if (rope_pairs > pairs_total) rope_pairs = pairs_total;

    const head_dim_f32: f32 = @floatFromInt(head_dim);
    const freq_step: f32 = @floatCast(std.math.pow(f64, @as(f64, s.base_frequency), @as(f64, -2.0 / head_dim_f32)));

    const out = try store.acquireMut(s.out);
    defer store.releaseMut(out.token);
    const x = try store.acquireConst(s.x);
    defer store.releaseConst(x.token);
    const positions = try store.acquireConst(s.positions);
    defer store.releaseConst(positions.token);
    const Ctx = struct {
        out: []u8,
        x: []const u8,
        positions: []align(1) const i32,
        dtype: types.DType,
        head_dim: usize,
        rope_pairs: usize,
        freq_step: f32,
        scale_factor: f32,

        /// Bytes of one position's run, `[heads, head_dim]`.
        fn runBytes(c: @This()) usize {
            return c.out.len / c.positions.len;
        }

        fn run(c: @This(), lo: usize, hi: usize, _: usize) BackendError!void {
            return switch (c.dtype) {
                .f32 => c.runAs(f32, lo, hi),
                .f16 => c.runAs(f16, lo, hi),
                else => BackendError.InvalidArgument,
            };
        }

        fn runAs(c: @This(), comptime T: type, lo: usize, hi: usize) void {
            const run_bytes = c.runBytes();
            rope_k.run(
                T,
                @ptrCast(c.out[lo * run_bytes .. hi * run_bytes]),
                @ptrCast(c.x[lo * run_bytes .. hi * run_bytes]),
                c.positions[lo..hi],
                c.head_dim,
                c.rope_pairs,
                c.freq_step,
                c.scale_factor,
            );
        }
    };
    const ctx: Ctx = .{
        .out = out.bytes,
        .x = x.bytes,
        .positions = @ptrCast(positions.bytes),
        .dtype = out.dtype,
        .head_dim = head_dim,
        .rope_pairs = rope_pairs,
        .freq_step = freq_step,
        .scale_factor = s.scale_factor,
    };
    return exec_utils.parallelRange(BackendError, pool, thread_count, ctx.positions.len, ctx.runBytes(), ctx, Ctx.run);
}

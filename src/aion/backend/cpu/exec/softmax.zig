// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");
const backend_mod = @import("../../backend.zig");
const types = @import("../../types.zig");

const thread_pool = @import("../../../runtime/thread_pool.zig");
const tensor_store = @import("../../../runtime/tensor_store.zig");
const executable = @import("../../../runtime/executable.zig");

const exec_utils = @import("utils.zig");
const simd = @import("../kernels/simd.zig");
const softmax_kernels = @import("../kernels/softmax.zig");

const BackendError = types.BackendError;
const ExecuteProgramError = backend_mod.ExecuteProgramError;

const MAX_RANK: usize = 8;

/// Softmax along the last axis, each row whole on one thread.
pub fn execSoftmax(
    pool: ?*thread_pool.ThreadPool,
    thread_count: usize,
    s: executable.StepSoftmax,
    store: tensor_store.TensorStore,
) ExecuteProgramError!void {
    const out_meta = try store.meta(s.out);
    if (out_meta.dtype != .f32 and out_meta.dtype != .f16) return BackendError.InvalidArgument;
    if ((try store.meta(s.a)).dtype != out_meta.dtype) return BackendError.InvalidArgument;
    if (out_meta.rank == 0) return BackendError.InvalidArgument;
    const cols = out_meta.shape[out_meta.rank - 1];
    if (cols == 0) return BackendError.InvalidArgument;
    var rows: usize = 1;
    for (out_meta.shape[0 .. out_meta.rank - 1]) |d| rows *= d;

    const out_view = try store.acquireMut(s.out);
    defer store.releaseMut(out_view.token);
    const a_view = try store.acquireConst(s.a);
    defer store.releaseConst(a_view.token);

    const Ctx = struct {
        dtype: types.DType,
        cols: usize,
        out: []u8,
        a: []const u8,

        fn run(c: @This(), lo: usize, hi: usize, _: usize) BackendError!void {
            const eb = c.dtype.info().block_bytes;
            const row_bytes = c.cols * eb;
            var max: [ROW_BLOCK]f32 = undefined;
            var sum: [ROW_BLOCK]f32 = undefined;
            var r0 = lo;
            while (r0 < hi) : (r0 += ROW_BLOCK) {
                const n = @min(ROW_BLOCK, hi - r0);
                @memset(max[0..n], -std.math.inf(f32));
                @memset(sum[0..n], 0.0);
                const shape = [2]usize{ n, c.cols };
                const strides = [2]isize{ @intCast(row_bytes), @intCast(eb) };
                const layout: types.Layout = .{ .rank = 2, .shape = &shape, .strides_bytes = &strides };
                const in: types.BufferViewConst = .{ .bytes = c.a[r0 * row_bytes ..][0 .. n * row_bytes], .dtype = c.dtype, .layout = layout };
                const out: types.BufferViewMut = .{ .bytes = c.out[r0 * row_bytes ..][0 .. n * row_bytes], .dtype = c.dtype, .layout = layout };
                if (c.dtype == .f16) {
                    softmax_kernels.updateMaxF16(max[0..n], in, 2);
                    softmax_kernels.sumExpF16(sum[0..n], in, max[0..n], 2);
                    softmax_kernels.expNormalizeStoreF16(out, in, max[0..n], sum[0..n], 2);
                } else {
                    softmax_kernels.updateMaxF32(max[0..n], in, 2);
                    softmax_kernels.expSumStoreF32(sum[0..n], out, in, max[0..n], 2);
                    softmax_kernels.normalizeF32(out, sum[0..n], 2);
                }
            }
        }
    };
    const ctx: Ctx = .{ .dtype = out_meta.dtype, .cols = cols, .out = out_view.bufferView().bytes, .a = a_view.bufferView().bytes };
    // Three passes over the row: two reads and a read-write.
    const row_bytes = cols * out_meta.dtype.info().block_bytes;
    return exec_utils.parallelRange(BackendError, pool, thread_count, rows, 3 * row_bytes, ctx, Ctx.run);
}

/// Rows one pass of `execSoftmax` holds maxima and sums for.
const ROW_BLOCK: usize = 256;

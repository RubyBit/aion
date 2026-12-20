// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! Reductions (`Reduce` steps) on the CPU.
//!
//! The input is `[outer, len, inner]` and the output `[outer, inner]`, both one flat
//! run. Three shapes of work follow from that:
//!   - one output (`outer = inner = 1`): threads fold slices of the run into their
//!     own partial, and the partials combine at the end;
//!   - `inner = 1`: each output folds one contiguous run of `len`;
//!   - otherwise a block of adjacent outputs folds row by row, so every read is
//!     contiguous too.

const std = @import("std");
const backend_mod = @import("../../backend.zig");
const types = @import("../../types.zig");
const reduce_k = @import("../kernels/reduce.zig");
const thread_pool = @import("../../../runtime/thread_pool.zig");
const tensor_store = @import("../../../runtime/tensor_store.zig");
const exec_utils = @import("utils.zig");
const executable = @import("../../../runtime/executable.zig");

const BackendError = types.BackendError;
const ExecuteProgramError = backend_mod.ExecuteProgramError;
const ReduceOp = types.ReduceOp;

/// Adjacent outputs a thread folds together when the reduced axis is not innermost.
const column_block: usize = 256;

/// `partials` holds one 4-byte accumulator per thread of the lane.
pub fn execReduce(
    pool: ?*thread_pool.ThreadPool,
    thread_count: usize,
    partials: []u32,
    s: *const executable.StepReduce,
    store: tensor_store.TensorStore,
) ExecuteProgramError!void {
    const out = try store.acquireMut(s.out);
    defer store.releaseMut(out.token);
    const a = try store.acquireConst(s.a);
    defer store.releaseConst(a.token);
    return switch (s.op) {
        inline else => |op| switch (a.dtype) {
            .f32 => run(op, f32, pool, thread_count, partials, s, out.bytes, a.bytes),
            .f16 => run(op, f16, pool, thread_count, partials, s, out.bytes, a.bytes),
            .i32 => if (op == .mean) BackendError.InvalidArgument else run(op, i32, pool, thread_count, partials, s, out.bytes, a.bytes),
            else => BackendError.InvalidArgument,
        },
    };
}

fn run(
    comptime op: ReduceOp,
    comptime T: type,
    pool: ?*thread_pool.ThreadPool,
    thread_count: usize,
    partials: []u32,
    s: *const executable.StepReduce,
    out: []u8,
    a: []const u8,
) ExecuteProgramError!void {
    const A = reduce_k.Acc(T);
    const Job = struct {
        src: [*]align(1) const T,
        dst: [*]align(1) T,
        len: usize,
        inner: usize,
        slots: []A,

        /// Thread `tid` folds `src[lo..hi]` into its own partial.
        fn slice(j: @This(), lo: usize, hi: usize, tid: usize) BackendError!void {
            j.slots[tid] = reduce_k.fold(op, T, j.slots[tid], j.src + lo, hi - lo);
        }

        /// Outputs `lo..hi`, each one contiguous run.
        fn rows(j: @This(), lo: usize, hi: usize, _: usize) BackendError!void {
            for (lo..hi) |o| {
                const r = reduce_k.fold(op, T, reduce_k.identity(op, A), j.src + o * j.len, j.len);
                j.dst[o] = reduce_k.finish(op, T, r, j.len);
            }
        }

        /// Outputs `lo..hi`, folded a block of adjacent ones at a time.
        fn columns(j: @This(), lo: usize, hi: usize, _: usize) BackendError!void {
            var acc: [column_block]A = undefined;
            var q = lo;
            while (q < hi) {
                // A run of outputs inside one outer row, at most a block wide.
                const o = q / j.inner;
                const c0 = q % j.inner;
                const n = @min(column_block, j.inner - c0, hi - q);
                @memset(acc[0..n], reduce_k.identity(op, A));
                const base = j.src + o * j.len * j.inner + c0;
                for (0..j.len) |r| {
                    const row = base + r * j.inner;
                    for (acc[0..n], 0..) |*x, c| x.* = reduce_k.combine(op, x.*, reduce_k.widen(T, row[c]));
                }
                for (acc[0..n], 0..) |x, c| j.dst[q + c] = reduce_k.finish(op, T, x, j.len);
                q += n;
            }
        }
    };
    const job: Job = .{
        .src = @ptrCast(a.ptr),
        .dst = @ptrCast(out.ptr),
        .len = s.len,
        .inner = s.inner,
        .slots = @ptrCast(partials[0..@max(thread_count, 1)]),
    };
    const outputs = @as(usize, s.outer) * s.inner;
    if (outputs == 1) {
        @memset(job.slots, reduce_k.identity(op, A));
        try exec_utils.parallelRange(BackendError, pool, thread_count, s.len, @sizeOf(T), job, Job.slice);
        var r = reduce_k.identity(op, A);
        for (job.slots) |x| r = reduce_k.combine(op, r, x);
        job.dst[0] = reduce_k.finish(op, T, r, s.len);
    } else if (s.inner == 1) {
        try exec_utils.parallelRange(BackendError, pool, thread_count, outputs, s.len * @sizeOf(T), job, Job.rows);
    } else {
        try exec_utils.parallelRange(BackendError, pool, thread_count, outputs, s.len * @sizeOf(T), job, Job.columns);
    }
}

// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");
const backend_mod = @import("../../backend.zig");
const types = @import("../../types.zig");
const thread_pool = @import("../../../runtime/thread_pool.zig");
const tensor_store = @import("../../../runtime/tensor_store.zig");
const executable = @import("../../../runtime/executable.zig");

const BackendError = types.BackendError;
const DType = types.DType;
const ExecuteProgramError = backend_mod.ExecuteProgramError;

const MAX_RANK: usize = 8;

/// Bytes of work below which forking the pool costs more than it saves, and the
/// size of one chunk of work when it does fork.
pub const parallel_min_bytes: usize = 256 * 1024;

/// Run `body(ctx, start, end)` over `[0, units)` -- elements, rows, whatever unit the
/// caller splits by, each `unit_bytes` of work. The range is cut into one chunk per
/// ~256 KiB of work, and the pool wakes only as many workers as there are chunks:
/// forking costs far more than a light op on a small tensor (a 512 KiB row gather is
/// 0.008 ms inline, 0.25 ms across 32 threads), so work earns threads by volume, and
/// a few-KiB decode tensor never forks at all. Work enough for every thread is cut
/// several chunks per thread and claimed on demand, so fast cores are not left
/// waiting on slow ones (hybrid CPUs mix both).
/// A compute-bound caller counts one multiply-add as one byte: both come to roughly
/// a nanosecond per few hundred on one core, which is what the threshold weighs.
/// `body` must be safe to run on disjoint ranges concurrently; its last argument is
/// the running thread's id, for per-thread scratch.
pub fn parallelRange(
    comptime E: type,
    pool: ?*thread_pool.ThreadPool,
    thread_count: usize,
    units: usize,
    unit_bytes: usize,
    ctx: anytype,
    comptime body: fn (@TypeOf(ctx), usize, usize, usize) E!void,
) E!void {
    const p = pool orelse return body(ctx, 0, units, 0);
    const total = std.math.mul(usize, units, unit_bytes) catch std.math.maxInt(usize);
    const by_volume = @min(units, total / parallel_min_bytes);
    if (@min(thread_count, by_volume) < 2) return body(ctx, 0, units, 0);
    const claim = by_volume >= thread_count;
    const chunks = if (claim) @min(by_volume, CLAIM_CHUNKS_PER_THREAD * thread_count) else by_volume;
    const Job = struct {
        ctx: @TypeOf(ctx),
        units: usize,
        chunks: usize,
        failure: std.atomic.Value(u16) = .init(0),

        fn run(raw: *anyopaque, start: usize, end: usize, tid: usize) E!void {
            const job: *@This() = @ptrCast(@alignCast(raw));
            return body(job.ctx, start * job.units / job.chunks, end * job.units / job.chunks, tid);
        }

        fn runClaimed(raw: *anyopaque, start: usize, end: usize, tid: usize) void {
            const job: *@This() = @ptrCast(@alignCast(raw));
            if (job.failure.load(.monotonic) != 0) return;
            run(raw, start, end, tid) catch |err| {
                _ = job.failure.cmpxchgStrong(0, @intFromError(err), .release, .monotonic);
            };
        }
    };
    var job: Job = .{ .ctx = ctx, .units = units, .chunks = chunks };
    if (!claim) return p.parallelForFallible(E, &job, chunks, 1, Job.run);
    p.parallelForDynamic(&job, chunks, 1, Job.runClaimed);
    const failure = job.failure.load(.acquire);
    if (failure != 0) return @errorCast(@errorFromInt(failure));
}

/// Chunks per thread `parallelRange` cuts work into when every thread has some.
const CLAIM_CHUNKS_PER_THREAD: usize = 4;

/// `v` restricted to `[lo, hi)` along `axis`; its shape is written into `shape`, which
/// must outlive the result. Works for const and mutable buffer views alike.
pub fn sliceAxis(v: anytype, axis: usize, lo: usize, hi: usize, shape: *[8]usize) @TypeOf(v) {
    const r: usize = v.layout.rank;
    @memcpy(shape[0..r], v.layout.shape);
    shape[axis] = hi - lo;
    const stride: usize = @intCast(v.layout.strides_bytes[axis]);
    var sub = v;
    sub.bytes = v.bytes[lo * stride ..];
    sub.layout.shape = shape[0..r];
    return sub;
}

pub fn elemCountFromView(view: anytype) usize {
    // view.layout.rank is u8; shape slice length matches rank.
    if (view.layout.rank == 0) return 1;
    var acc: usize = 1;
    var d: usize = 0;
    while (d < @as(usize, view.layout.rank)) : (d += 1) {
        acc *= view.layout.shape[d];
    }
    return acc;
}

fn scalarElemBytes(dtype: DType) ExecuteProgramError!usize {
    return switch (dtype) {
        .f32 => 4,
        .f16 => 2,
        .i8 => 1,
        .i32 => 4,
        else => return BackendError.InvalidArgument,
    };
}

pub fn elemCountFromShape(shape: []const usize) ExecuteProgramError!usize {
    if (shape.len == 0) return BackendError.InvalidArgument;
    var acc: usize = 1;
    for (shape) |d| {
        acc = std.math.mul(usize, acc, d) catch return BackendError.InvalidArgument;
    }
    return acc;
}

/// `dst` takes `src`'s elements in row-major order under a new shape: one copy.
pub fn reshapeCopyScalar(store: tensor_store.TensorStore, dst_id: tensor_store.TensorId, src_id: tensor_store.TensorId) ExecuteProgramError!void {
    const dst_meta = try store.meta(dst_id);
    const src_meta = try store.meta(src_id);
    if (dst_meta.dtype != src_meta.dtype) return BackendError.InvalidArgument;
    _ = try scalarElemBytes(dst_meta.dtype);
    if (try elemCountFromShape(src_meta.shape) != try elemCountFromShape(dst_meta.shape)) return BackendError.InvalidArgument;

    const src = try store.acquireConst(src_id);
    defer store.releaseConst(src.token);
    const dst = try store.acquireMut(dst_id);
    defer store.releaseMut(dst.token);
    if (dst.bytes.len != src.bytes.len) return BackendError.InvalidArgument;
    @memcpy(dst.bytes, src.bytes);
}

/// Inputs joined along `axis`: with the output viewed as `[outer, axis_total * inner]`,
/// each input fills one contiguous run of every outer row.
pub fn concatScalar(step: executable.StepConcatScalar, store: tensor_store.TensorStore) ExecuteProgramError!void {
    const out_meta = try store.meta(step.out);
    const rank: usize = out_meta.rank;
    if (rank == 0 or rank > MAX_RANK or step.axis >= rank) return BackendError.InvalidArgument;
    const count: usize = step.input_count;
    if (count == 0) return BackendError.InvalidArgument;
    const elem: usize = try scalarElemBytes(out_meta.dtype);

    var outer: usize = 1;
    for (out_meta.shape[0..step.axis]) |n| outer *= n;
    var inner: usize = 1;
    for (out_meta.shape[step.axis + 1 .. rank]) |n| inner *= n;
    const out_row = out_meta.shape[step.axis] * inner * elem;

    const out = try store.acquireMut(step.out);
    defer store.releaseMut(out.token);

    var at: usize = 0;
    for (step.inputs[0..count]) |in_id| {
        const m = try store.meta(in_id);
        if (m.dtype != out_meta.dtype or m.rank != rank) return BackendError.InvalidArgument;
        for (0..rank) |d| if (d != step.axis and m.shape[d] != out_meta.shape[d]) return BackendError.InvalidArgument;
        const run = m.shape[step.axis] * inner * elem;
        if (at + run > out_row) return BackendError.InvalidArgument;
        const in = try store.acquireConst(in_id);
        defer store.releaseConst(in.token);
        for (0..outer) |o| @memcpy(out.bytes[o * out_row + at ..][0..run], in.bytes[o * run ..][0..run]);
        at += run;
    }
    if (at != out_row) return BackendError.InvalidArgument;
}

test "reshapeCopyScalar: preserves row-major order" {
    const manager_mod = @import("../../../storage/manager.zig");
    const testing = std.testing;

    var sm = manager_mod.StorageManager.init(testing.allocator);
    defer sm.deinit();

    const src_id = try sm.createTensor(.f32, &.{ 2, 4 }, .{});
    const dst_id = try sm.createTensor(.f32, &.{ 4, 2 }, .{});
    var vals: [8]f32 = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
    try sm.writeFromPackedScalar(src_id, std.mem.sliceAsBytes(vals[0..]));
    try reshapeCopyScalar(sm.tensorStore(), dst_id, src_id);

    var out: [8]f32 = undefined;
    try sm.readToPackedScalar(dst_id, std.mem.sliceAsBytes(out[0..]));
    try testing.expectEqualSlices(f32, vals[0..], out[0..]);
}

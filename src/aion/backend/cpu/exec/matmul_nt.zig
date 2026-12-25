// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");
const backend_mod = @import("../../backend.zig");
const types = @import("../../types.zig");
const thread_pool = @import("../../../runtime/thread_pool.zig");
const matmul_nt_q = @import("../kernels/matmul_nt_q.zig");
const tensor_store = @import("../../../runtime/tensor_store.zig");
const executable = @import("../../../runtime/executable.zig");
const exec_utils = @import("utils.zig");
const graph = @import("../../../graph/graph.zig");

const matmul_nt_registry = @import("../registry/matmul_nt_registry.zig");
const Batched = @import("matmul.zig").Batched;

const BackendError = types.BackendError;
const ExecuteProgramError = backend_mod.ExecuteProgramError;
const DType = types.DType;

/// Elements per q8_0 block (2-byte f16 scale + 32 i8 values on disk). Only the element
/// count matters here; the kernels own the byte layout.
const Q8_0_BLOCK_ELEMS: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;

/// Least weight a worker's column run should stream to be worth handing out. In bytes,
/// not columns: a column is 17x more weight at K=8192 than at K=512.
const MIN_CHUNK_BYTES: usize = 64 * 1024;

/// Rows of A that count as one stream of B against `MIN_CHUNK_BYTES`. Counting each row
/// wakes every thread for a product of a few, which costs more than it saves: streaming
/// ASR (M = 2) ran 1.4x slower on 32 threads. Counting too few starves a small B of
/// tasks: at 32, a 256x256 B and an A of 31 rows ran 1.5x slower on 4 threads.
const ROWS_PER_STREAM: usize = 4;

pub const MatMulNtExecCtx = struct {
    matmul_nt: matmul_nt_registry.Kernels,
    /// One shared staging buffer for the quantized activation. Shared, not
    /// per-thread: every run of B reads the same rows and none of them writes.
    scratch: []align(32) u8 = &[_]u8{},
    /// The detected L2, which sizes the activation panel; 0 when unknown.
    l2_bytes: usize = 0,
    /// The detected L1D, which sizes the rows one kernel call holds; 0 when unknown.
    l1d_bytes: usize = 0,
};

/// Rows of A a kernel call sweeps B's chunk with: as many as fill half of L1,
/// leaving the rest to the B blocks in flight. Without a detected L1D, 32 KiB is
/// under what any current core has.
fn blockRows(l1d_bytes: usize, row_bytes: usize) usize {
    const budget: usize = if (l1d_bytes != 0) l1d_bytes / 2 else 16 * 1024;
    return @max(@as(usize, 1), budget / row_bytes);
}

/// Activation rows to quantize and sweep B with at once.
///
/// Every panel costs one full pass over B, so taller is fewer passes; but inside
/// a pass the panel is re-read for each group of B's rows, so past the cache it
/// comes from memory every time. Half of L2 leaves the other half to B. Without
/// a detected L2, 256 KiB is under what any current core has.
fn panelRows(l2_bytes: usize, room_bytes: usize, row_bytes: usize) usize {
    const budget: usize = if (l2_bytes != 0) l2_bytes / 2 else 256 * 1024;
    return @max(@as(usize, 1), @min(budget, room_bytes) / row_bytes);
}

/// `rows` cut to whole tiles, one at least.
fn wholeTiles(rows: usize, row_tile: usize) usize {
    return @max(row_tile, rows - rows % row_tile);
}

/// C[m, n] = alpha * sum_k A[m, k] * B[n, k]  +  beta * C[m, n], over each batch.
/// Shapes and types are `StepMatMulNT`'s, which the compiler checked; a float B is one
/// matrix.
///
/// B's rows are C's columns, so work splits into runs of them: a run needs no more
/// of B than a slice, and C keeps its full width as its row stride.
pub fn execMatMulNT(
    ctx: *const MatMulNtExecCtx,
    pool: ?*thread_pool.ThreadPool,
    thread_count: usize,
    s: executable.StepMatMulNT,
    store: tensor_store.TensorStore,
) ExecuteProgramError!void {
    var c_meta = try store.meta(s.c);
    var a_meta = try store.meta(s.a);
    var b_meta = try store.meta(s.b);

    const float: DType = if (b_meta.dtype == .f16) .f16 else .f32;
    if (c_meta.dtype != float or a_meta.dtype != float) return BackendError.InvalidArgument;
    const k: usize = b_meta.dtype.info().wholeBlocks(b_meta.shape[b_meta.rank - 1]);
    const n: usize = b_meta.shape[b_meta.rank - 2];
    if (a_meta.shape[a_meta.rank - 1] != k or c_meta.shape[c_meta.rank - 1] != n) return BackendError.InvalidArgument;

    const a_view = try store.acquireConst(s.a);
    defer store.releaseConst(a_view.token);
    const b_view = try store.acquireConst(s.b);
    defer store.releaseConst(b_view.token);
    const c_view = try store.acquireMut(s.c);
    defer store.releaseMut(c_view.token);

    const eb: usize = float.info().block_bytes;
    const b_row_bytes: usize = switch (b_meta.dtype) {
        .q8_0 => (k / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES,
        .f32, .f16 => k * eb,
        else => return BackendError.Unsupported,
    };

    // One matrix for every row of A: its batches fold into M.
    var folded: [3][2]usize = undefined;
    if (s.a_strides == null and !graph.isBatched(b_meta.shape)) {
        const m = c_view.bytes.len / (n * eb);
        if (a_view.bytes.len < m * k * eb) return BackendError.InvalidArgument;
        folded = .{ .{ m, n }, .{ m, k }, .{ n, k } };
        for ([_]*tensor_store.TensorMeta{ &c_meta, &a_meta, &b_meta }, &folded) |meta, *shape| {
            meta.shape = shape;
            meta.rank = 2;
        }
    }
    const m = c_meta.shape[c_meta.rank - 2];
    const b_matrix = b_meta.block_order.wholeGroups(n) * b_row_bytes;
    const batched: Batched = .init(c_meta, a_meta, b_meta, b_matrix, s.a_strides, c_view.bytes, a_view.bytes, b_view.bytes);

    var runner: Runner = .{
        .batched = &batched,
        .m = m,
        .n = n,
        .k = k,
        .b_row_bytes = b_row_bytes,
        .alpha = s.alpha,
        .beta = s.beta,
        .float_bytes = eb,
    };
    if (b_meta.dtype != .q8_0) {
        runner.rows = m * batched.count();
        runner.a = .{ .float = if (float == .f16) ctx.matmul_nt.matmul_f16 else ctx.matmul_nt.matmul_f32 };
        return runner.run(pool, thread_count);
    }

    // A panel at a time, each quantized once for every run of B to share — they all
    // read the same activation. Decode is a single panel.
    const kernel = ctx.matmul_nt.q8Kernel(b_meta.block_order, m, n, m * n * k * batched.count() / @max(thread_count, 1));
    const a_row_bytes: usize = matmul_nt_q.preparedBytes(1, k);
    if (ctx.scratch.len < kernel.row_tile * a_row_bytes) return BackendError.Unsupported;
    runner.row_tile = kernel.row_tile;
    runner.block_rows = wholeTiles(blockRows(ctx.l1d_bytes, a_row_bytes), runner.row_tile);
    const per_panel: usize = wholeTiles(panelRows(ctx.l2_bytes, ctx.scratch.len, a_row_bytes), runner.row_tile);
    const rows_total = runner.batchRows() * batched.count();
    var row0: usize = 0;
    while (row0 < rows_total) : (row0 += per_panel) {
        runner.row0 = row0;
        runner.rows = @min(per_panel, rows_total - row0);
        runner.a = .{ .q8_0 = .{ .rows = ctx.scratch[0 .. runner.rows * a_row_bytes], .row_bytes = a_row_bytes, .kernel = kernel } };
        try runner.run(pool, thread_count);
    }
}

/// What quantizing one element of A costs, in the multiply-adds `parallelRange` counts.
const PREPARE_COST: usize = 4;

const Runner = struct {
    batched: *const Batched,
    /// One batch's product.
    m: usize,
    n: usize,
    k: usize,
    b_row_bytes: usize,
    alpha: f32,
    beta: f32,
    /// Bytes per element of A and C.
    float_bytes: usize,
    /// Rows of A the kernel takes prepared together (`Q8Kernel.row_tile`). A batch
    /// starts a tile, so its rows count as whole ones (`batchRows`).
    row_tile: usize = 1,
    /// The panel this pass computes: rows `[row0, row0 + rows)` of C, counted through
    /// its batches, in whole tiles.
    row0: usize = 0,
    rows: usize = 0,
    /// Rows a kernel call takes at once (see `blockRows`).
    block_rows: usize = std.math.maxInt(usize),
    a: union(enum) {
        /// A as it is, all of it.
        float: matmul_nt_registry.MatMulNtFn,
        /// The panel's rows, prepared for the kernel.
        q8_0: struct { rows: []u8, row_bytes: usize, kernel: matmul_nt_registry.Q8Kernel },
    } = undefined,

    /// Rows a batch takes up in a panel.
    fn batchRows(self: *const Runner) usize {
        return std.mem.alignForward(usize, self.m, self.row_tile);
    }

    /// Prepare row tiles `[lo, hi)` of the panel.
    fn prepare(self: *const Runner, lo: usize, hi: usize, _: usize) BackendError!void {
        const q = self.a.q8_0;
        const lda = self.batched.lda;
        for (lo..hi) |tile| {
            const at = self.row0 + tile * self.row_tile;
            const row = at % self.batchRows();
            const a = self.batched.a[self.batched.offsets(at / self.batchRows()).a + row * lda * @sizeOf(f32) ..];
            try q.kernel.prepare(q.rows[tile * self.row_tile * q.row_bytes ..], a, lda, @min(self.row_tile, self.m - row), self.k);
        }
    }

    /// Units `[start, end)` of the panel: each is one batch's rows against one of the
    /// `runs` runs of its columns. A run starts on a group boundary: a grouped B
    /// shares a block's bytes across its rows, so a split inside a group would
    /// address the wrong ones. With `prepares` a unit, then the only one to read its
    /// rows of A, quantizes them first.
    fn runUnits(self: *const Runner, runs: usize, prepares: bool, start: usize, end: usize) ExecuteProgramError!void {
        const group: usize = if (self.a == .q8_0) self.a.q8_0.kernel.col_tile else 1;
        const run_cols = std.mem.alignForward(usize, std.math.divCeil(usize, self.n, runs) catch unreachable, group);
        for (start..end) |unit| {
            const z = self.row0 / self.batchRows() + unit / runs;
            const col_lo = (unit % runs) * run_cols;
            if (col_lo >= self.n) continue;
            const cols: usize = @min(run_cols, self.n - col_lo);
            const batch_row = z * self.batchRows();
            const row_lo = @max(self.row0, batch_row);
            const row_hi = @min(self.row0 + self.rows, batch_row + self.m);
            if (prepares) try self.prepare((row_lo - self.row0) / self.row_tile, std.math.divCeil(usize, row_hi - self.row0, self.row_tile) catch unreachable, 0);
            const at = self.batched.offsets(z);
            const b_run = self.batched.b[at.b + col_lo * self.b_row_bytes ..];
            const c_run = self.batched.c[at.c + ((row_lo - batch_row) * self.n + col_lo) * self.float_bytes ..];

            // Rows go in blocks that fit L1: a kernel sweeps every column for each
            // row it holds, so a block re-reads this run of B from L2 once, where
            // all the rows at once would re-read A per column group.
            const rows = row_hi - row_lo;
            var r0: usize = 0;
            while (r0 < rows) : (r0 += self.block_rows) {
                const params: types.MatMulParams = .{
                    .m = @min(self.block_rows, rows - r0),
                    .n = cols,
                    .k = self.k,
                    .ldc = self.n,
                    .alpha = self.alpha,
                    .beta = self.beta,
                };
                const c_block = c_run[r0 * self.n * self.float_bytes ..];
                switch (self.a) {
                    .q8_0 => |q| try q.kernel.run(params, c_block, q.rows[(row_lo - self.row0 + r0) * q.row_bytes ..], b_run),
                    .float => |kernel| try kernel(params, c_block, self.batched.a[at.a + r0 * self.k * self.float_bytes ..], b_run),
                }
            }
        }
    }

    fn run(self: *const Runner, pool: ?*thread_pool.ThreadPool, thread_count: usize) ExecuteProgramError!void {
        const batches = (self.row0 + self.rows - 1) / self.batchRows() - self.row0 / self.batchRows() + 1;
        // Tasks per thread, for claiming to even out cores of unequal speed. At decode a
        // task is its stream of B and a few suffice; with rows to sweep it is heavy, and
        // the last wave idles the rest: prefill gained up to 16. Never one so short its
        // stream of B is not worth handing out.
        const per_thread: usize = if (self.rows > 1) 16 else 4;
        const streams = batches * @max(1, self.rows / batches / ROWS_PER_STREAM);
        const by_work = @max(@as(usize, 1), (self.n * self.b_row_bytes *| streams) / MIN_CHUNK_BYTES);
        const tasks = @min(thread_count * per_thread, by_work);
        // A batch is cut into runs only when there are fewer of them than tasks. Whole
        // ones prepare their own rows; runs share them, so those are prepared ahead,
        // split by row tile: at prefill the whole activation would wait on one thread.
        const forks = pool != null and thread_count > 1 and tasks >= 2;
        const runs = if (forks) std.math.divCeil(usize, tasks, batches) catch unreachable else 1;
        const prepares = self.a == .q8_0 and forks and runs == 1;
        if (self.a == .q8_0 and !prepares) try exec_utils.parallelRange(BackendError, pool, thread_count, self.rows / self.row_tile, self.row_tile * self.k * PREPARE_COST, self, prepare);
        if (!forks) return self.runUnits(1, false, 0, batches);

        const Task = struct {
            runner: *const Runner,
            runs: usize,
            prepares: bool,
            failure: std.atomic.Value(u16) = .init(0),

            fn claim(ctx_any: *anyopaque, start: usize, end: usize, _: usize) void {
                const t: *@This() = @ptrCast(@alignCast(ctx_any));
                if (t.failure.load(.monotonic) != 0) return;
                t.runner.runUnits(t.runs, t.prepares, start, end) catch |e| {
                    _ = t.failure.cmpxchgStrong(0, @intFromError(e), .release, .monotonic);
                };
            }
        };
        // Uniform cost per task, non-uniform cores: let them claim on demand. A task is
        // tens of kilobytes of weights, so the atomic that hands it out costs nothing
        // beside it.
        var task: Task = .{ .runner = self, .runs = runs, .prepares = prepares };
        const units = batches * runs;
        pool.?.parallelForDynamic(@ptrCast(&task), units, @max(1, units / tasks), Task.claim);
        const failure = task.failure.load(.acquire);
        if (failure != 0) return @errorCast(@errorFromInt(failure));
    }
};

// Rows are independent: how many share a panel, and which kernel takes them, may
// change speed but never a bit of the result.
test "matmul_nt: results do not depend on how A is split into panels" {
    const manager_mod = @import("../../../storage/manager.zig");
    const cpu_target = @import("../registry/cpu_target.zig");
    const testing = std.testing;

    const batches: usize = 3;
    const k: usize = 512;
    const n: usize = 32;
    const kernels = comptime matmul_nt_registry.selectForTarget(cpu_target.compiled).kernels;
    var without_sme = kernels;
    without_sme.matmul_q8_0_sme = null;
    const order = comptime matmul_nt_q.blockOrderFor(kernels.tuning);

    // Rows too few for a tile, then whole tiles and a rest.
    for ([_]usize{ 7, 37 }) |m| {
        var sm = manager_mod.StorageManager.init(testing.allocator);
        defer sm.deinit();

        var a_vals: [batches * 37 * k]f32 = undefined;
        for (&a_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) * 0.03;
        const a = try sm.createTensor(.f32, &.{ batches, m, k }, .{});
        try sm.writeFromPackedScalar(a, std.mem.sliceAsBytes(a_vals[0 .. batches * m * k]));

        // n is whole groups of any order, so the batches' rows follow on.
        comptime std.debug.assert(order.wholeGroups(n) == n);
        var b_bytes: [batches * n * (k / 32) * 34]u8 = undefined;
        for (0..batches * n) |row| for (0..k / 32) |kb| {
            const bi = row * (k / 32) + kb;
            var block: [34]u8 = undefined;
            std.mem.writeInt(u16, block[0..2], @bitCast(@as(f16, 0.01)), .little);
            for (block[2..], 0..) |*q, i| q.* = @truncate(bi *% 13 +% i *% 7);
            order.storeBlock(&b_bytes, k / 32, row, kb, &block);
        };
        const b = try sm.createTensor(.q8_0, &.{ batches, n, k }, .{ .quant_axis = 2, .block_order = order });
        try sm.writeFromPackedQuant(b, &b_bytes);

        const row_bytes = comptime matmul_nt_q.preparedBytes(1, k);
        const kernel = kernels.q8Kernel(order, m, n, batches * m * n * k);
        // The longer A is enough work for the SME kernel, where there is one.
        if (kernels.matmul_q8_0_sme) |sme| try testing.expectEqual(m == 37, kernel.run == sme.run);
        var scratch: [batches * 48 * row_bytes]u8 align(32) = undefined;
        var out: [3][batches * 37 * n]f32 = undefined;
        // Every row in one panel, then as few as a panel can hold, then the plain kernel.
        const Case = struct { room: usize, kernels: matmul_nt_registry.Kernels };
        for ([_]Case{
            .{ .room = scratch.len, .kernels = kernels },
            .{ .room = 2 * kernel.row_tile * row_bytes, .kernels = kernels },
            .{ .room = scratch.len, .kernels = without_sme },
        }, &out) |case, *result| {
            const c = try sm.createTensor(.f32, &.{ batches, m, n }, .{});
            const ctx: MatMulNtExecCtx = .{ .matmul_nt = case.kernels, .scratch = scratch[0..case.room] };
            try execMatMulNT(&ctx, null, 1, .{ .c = c, .a = a, .b = b, .alpha = 1.0, .beta = 0.0 }, sm.tensorStore());
            try sm.readToPackedScalar(c, std.mem.sliceAsBytes(result[0 .. batches * m * n]));
        }
        for (out[1..]) |other| try testing.expectEqualSlices(f32, out[0][0 .. batches * m * n], other[0 .. batches * m * n]);
    }
}

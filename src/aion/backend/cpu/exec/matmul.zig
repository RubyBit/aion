// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");
const backend_mod = @import("../../backend.zig");
const types = @import("../../types.zig");

const executable = @import("../../../runtime/executable.zig");
const thread_pool = @import("../../../runtime/thread_pool.zig");
const tensor_store = @import("../../../runtime/tensor_store.zig");

const simd = @import("../kernels/simd.zig");
const matmul_registry = @import("../registry/matmul_registry.zig");
const matmul_q_registry = @import("../registry/matmul_q_registry.zig");
const matvec_registry = @import("../registry/matvec_registry.zig");
const matmul_routing = @import("../registry/matmul_routing.zig");
const exec_utils = @import("utils.zig");
const backend_utils = @import("../../utils.zig");

const BackendError = types.BackendError;
const DType = types.DType;
const MatMulParams = types.MatMulParams;
const ExecuteProgramError = backend_mod.ExecuteProgramError;

pub const MatMulExecCtx = struct {
    allocator: std.mem.Allocator,
    pool: ?*thread_pool.ThreadPool,
    thread_count: usize,

    matmul_f32: matmul_registry.F32Kernels,
    matmul_q: matmul_q_registry.Choice,
    matvec: matvec_registry.Kernels,

    // Per-thread scratch.
    matmul_scratch: [][]align(32) u8,
};

/// The `alpha` and `beta` of `C = alpha * A @ B + beta * C`.
pub const Scale = struct {
    alpha: f32 = 1.0,
    beta: f32 = 0.0,
};

/// `C = alpha * A @ B + beta * C`. A rank-2 B is one weight shared by every row of
/// A, so A's and C's leading dims fold into M; a batched B runs one 2D matmul per
/// batch, its size-1 or missing leading batch dims broadcast.
///
/// An f16 B comes with an f16 A, and the kernels read both in place. They sum in f32:
/// a matvec writes an f16 C itself, a GEMM goes through an f32 copy of it (`WideC`).
pub fn execMatMul(ctx: *MatMulExecCtx, s: executable.StepMatMul, store: tensor_store.TensorStore) ExecuteProgramError!void {
    const c_meta = try store.meta(s.c);
    const a_meta = try store.meta(s.a);
    const b_meta = try store.meta(s.b);
    switch (b_meta.dtype) {
        .f32, .f16, .q8_0, .q4_0 => {},
        else => return BackendError.Unsupported,
    }
    if (a_meta.rank != c_meta.rank or b_meta.rank < 2 or b_meta.rank > c_meta.rank) return BackendError.InvalidArgument;

    const a_view = try store.acquireConst(s.a);
    defer store.releaseConst(a_view.token);
    const b_view = try store.acquireConst(s.b);
    defer store.releaseConst(b_view.token);
    const c_view = try store.acquireMut(s.c);
    defer store.releaseMut(c_view.token);

    const scale: Scale = .{ .alpha = s.alpha, .beta = s.beta };
    const m = if (b_meta.rank == 2 and s.a_strides == null) rowsOf(c_meta) else c_meta.shape[c_meta.rank - 2];
    if (c_meta.dtype == .f32 or matvecRoute(m, b_meta.dtype, c_meta.dtype))
        return matmulFlat(ctx, scale, s.a_strides, c_meta, a_meta, b_meta, c_view.bytes, a_view.bytes, b_view.bytes);

    const wide: WideC = try .init(ctx, c_view.bytes, scale.beta);
    defer wide.deinit(ctx);
    var wide_meta = c_meta;
    wide_meta.dtype = .f32;
    try matmulFlat(ctx, scale, s.a_strides, wide_meta, a_meta, b_meta, std.mem.sliceAsBytes(wide.floats), a_view.bytes, b_view.bytes);
    try wide.store(ctx);
}

/// The f32 copy of an f16 C that a GEMM accumulates in, rounded once at the end.
const WideC = struct {
    floats: []f32,
    halves: []align(1) f16,

    /// `beta` is what the GEMM scales C's old values by: at 0 they are not read.
    fn init(ctx: *MatMulExecCtx, c: []u8, beta: f32) ExecuteProgramError!WideC {
        const halves: []align(1) f16 = std.mem.bytesAsSlice(f16, c);
        const wide: WideC = .{ .floats = ctx.allocator.alloc(f32, halves.len) catch return BackendError.ExecutionFailed, .halves = halves };
        errdefer wide.deinit(ctx);
        if (beta != 0.0) try convert(ctx, wide.floats, halves);
        return wide;
    }

    fn deinit(wide: WideC, ctx: *MatMulExecCtx) void {
        ctx.allocator.free(wide.floats);
    }

    fn store(wide: WideC, ctx: *MatMulExecCtx) ExecuteProgramError!void {
        return convert(ctx, wide.halves, wide.floats);
    }

    /// `dst = src` between float types, across the pool.
    fn convert(ctx: *MatMulExecCtx, dst: anytype, src: anytype) ExecuteProgramError!void {
        const Job = struct {
            dst: @TypeOf(dst),
            src: @TypeOf(src),

            fn run(job: @This(), lo: usize, hi: usize, _: usize) ExecuteProgramError!void {
                for (job.dst[lo..hi], job.src[lo..hi]) |*d, v| d.* = @floatCast(v);
            }
        };
        const job: Job = .{ .dst = dst, .src = src };
        return exec_utils.parallelRange(ExecuteProgramError, ctx.pool, ctx.thread_count, src.len, @sizeOf(f32), job, Job.run);
    }
};

/// Bytes per element of the A that comes with a B of `b_dtype`.
fn aBytes(b_dtype: DType) usize {
    return if (b_dtype == .f16) @sizeOf(f16) else @sizeOf(f32);
}

fn matmulFlat(ctx: *MatMulExecCtx, scale: Scale, a_strides: ?executable.StepMatMul.AStrides, c_meta: tensor_store.TensorMeta, a_meta: tensor_store.TensorMeta, b_meta: tensor_store.TensorMeta, c_bytes: []u8, a_bytes: []const u8, b_bytes: []const u8) ExecuteProgramError!void {
    const cr: usize = c_meta.rank;
    const k: usize = a_meta.shape[a_meta.rank - 1];
    const n: usize = c_meta.shape[cr - 1];
    // A shared weight lets A's batches fold into M -- when its rows are one run.
    if (b_meta.rank == 2 and a_strides == null) {
        var m: usize = 1;
        for (c_meta.shape[0 .. cr - 1]) |d| m *= d;
        return gemm2D(ctx, scale, m, n, k, k, c_bytes, a_bytes, b_bytes, b_meta.dtype, c_meta.dtype);
    }

    const batched: Batched = .init(c_meta, a_meta, b_meta, a_strides, c_bytes, a_bytes, b_bytes);
    const m: usize = c_meta.shape[cr - 2];
    const batches = batched.count();

    // A GEMM per batch: one grid over every batch's tasks, sized so the whole of it
    // is about a task per thread.
    if (!matvecRoute(m, b_meta.dtype, c_meta.dtype)) {
        const threads_per_batch = std.math.divCeil(usize, @max(ctx.thread_count, 1), batches) catch unreachable;
        var plan = planGemm(ctx, scale, m, n, k, b_meta.dtype, threads_per_batch);
        plan.lda = batched.lda;
        const Job = struct {
            plan: GemmPlan,
            batched: Batched,
            scratch: [][]align(32) u8,

            fn run(x: @This(), lo: usize, hi: usize, tid: usize) BackendError!void {
                for (lo..hi) |i| {
                    const off = x.batched.offsets(i / x.plan.tasks);
                    try gemmTask(x.plan, i % x.plan.tasks, x.scratch[tid], x.batched.c[off.c..], x.batched.a[off.a..], x.batched.b[off.b..]);
                }
            }
        };
        const job: Job = .{ .plan = plan, .batched = batched, .scratch = ctx.matmul_scratch };
        return exec_utils.parallelRange(BackendError, ctx.pool, ctx.thread_count, batches * plan.tasks, plan.rows * plan.nc * plan.k, job, Job.run);
    }

    // Matvec-shaped batches: with a thread's worth of them, each thread takes whole
    // batches (alone, on its own scratch); otherwise the batches run in turn.
    const Job = struct {
        ctx: *MatMulExecCtx,
        scale: Scale,
        batched: Batched,
        m: usize,
        n: usize,
        k: usize,
        serial: bool,

        fn run(x: @This(), lo: usize, hi: usize, tid: usize) ExecuteProgramError!void {
            var solo: MatMulExecCtx = x.ctx.*;
            if (x.serial) {
                solo.pool = null;
                solo.thread_count = 1;
                solo.matmul_scratch = x.ctx.matmul_scratch[tid .. tid + 1];
            }
            for (lo..hi) |bi| {
                const off = x.batched.offsets(bi);
                try gemm2D(&solo, x.scale, x.m, x.n, x.k, x.batched.lda, x.batched.c[off.c..], x.batched.a[off.a..], x.batched.b[off.b..], x.batched.b_dtype, x.batched.c_dtype);
            }
        }
    };
    const whole_batches = ctx.pool != null and batches >= ctx.thread_count;
    const job: Job = .{ .ctx = ctx, .scale = scale, .batched = batched, .m = m, .n = n, .k = k, .serial = whole_batches };
    if (!whole_batches) return job.run(0, batches, 0);
    return exec_utils.parallelRange(ExecuteProgramError, ctx.pool, ctx.thread_count, batches, m * n * k * @sizeOf(f32), job, Job.run);
}

/// The batch coordinates of a batched matmul, as byte offsets into A, B and C.
const Batched = struct {
    rank: usize,
    shape: [MAX_RANK]usize,
    /// Per batch axis: bytes between consecutive coordinates, 0 where the operand
    /// broadcasts over it.
    a_stride: [MAX_RANK]usize,
    b_stride: [MAX_RANK]usize,
    c_stride: [MAX_RANK]usize,
    b_dtype: DType,
    c_dtype: DType,
    /// Elements between A's rows.
    lda: usize,
    a: []const u8,
    b: []const u8,
    c: []u8,

    const MAX_RANK: usize = 8;

    /// `a_strides`, when lowering folded a permute into A: its rows `row` apart and
    /// its batches, flattened over C's, `batch` apart.
    fn init(c_meta: tensor_store.TensorMeta, a_meta: tensor_store.TensorMeta, b_meta: tensor_store.TensorMeta, a_strides: ?executable.StepMatMul.AStrides, c: []u8, a: []const u8, b: []const u8) Batched {
        const r: usize = c_meta.rank;
        const k: usize = a_meta.shape[r - 1];
        var x: Batched = .{ .rank = r - 2, .shape = undefined, .a_stride = undefined, .b_stride = undefined, .c_stride = undefined, .b_dtype = b_meta.dtype, .c_dtype = c_meta.dtype, .lda = if (a_strides) |st| st.row else k, .a = a, .b = b, .c = c };
        // B is right-aligned against C: an axis it lacks is one it broadcasts over.
        const b_off: usize = r - b_meta.rank;
        const bDim = struct {
            fn of(meta: tensor_store.TensorMeta, off: usize, axis: usize) usize {
                return if (axis < off) 1 else meta.shape[axis - off];
            }
        }.of;
        // One matrix of each (a quantized B is packed blocks).
        var a_run: usize = (if (a_strides) |st| st.batch else a_meta.shape[r - 2] * k) * aBytes(b_meta.dtype);
        var b_run: usize = backend_utils.packedBytes(b_meta.dtype, b_meta.shape[b_meta.rank - 2 ..], 0) catch 0;
        var c_run: usize = c_meta.shape[r - 2] * c_meta.shape[r - 1] * c_meta.dtype.info().block_bytes;
        var axis = r - 2;
        while (axis > 0) {
            axis -= 1;
            const bd: usize = bDim(b_meta, b_off, axis);
            x.shape[axis] = c_meta.shape[axis];
            // A strided A matches C's batch, which is what its stride flattens over.
            const ad: usize = if (a_strides != null) c_meta.shape[axis] else a_meta.shape[axis];
            x.a_stride[axis] = if (ad == 1) 0 else a_run;
            x.b_stride[axis] = if (bd == 1) 0 else b_run;
            x.c_stride[axis] = c_run;
            a_run *= ad;
            b_run *= bd;
            c_run *= c_meta.shape[axis];
        }
        return x;
    }

    fn count(x: Batched) usize {
        var n: usize = 1;
        for (x.shape[0..x.rank]) |d| n *= d;
        return n;
    }

    const Offsets = struct { a: usize = 0, b: usize = 0, c: usize = 0 };

    /// Batch `bi` of C, and the batch of A and of B it reads.
    fn offsets(x: Batched, bi: usize) Offsets {
        var rem = bi;
        var off: Offsets = .{};
        var axis: usize = x.rank;
        while (axis > 0) {
            axis -= 1;
            const coord = rem % x.shape[axis];
            rem /= x.shape[axis];
            off.a += coord * x.a_stride[axis];
            off.b += coord * x.b_stride[axis];
            off.c += coord * x.c_stride[axis];
        }
        return off;
    }
};

/// Columns a matvec thread takes at a time: a multiple of every kernel's column
/// step, and wide enough that a call's fixed cost stays small next to its reads.
const MATVEC_COLUMN_GROUP: usize = 16;

/// Whether `m` rows against a B of `b_dtype` go through a matvec kernel rather than
/// a packed GEMM: one row of floats, all of one type, or up to `Q8_DIRECT_MAX_M` rows
/// of q8.
fn matvecRoute(m: usize, b_dtype: DType, c_dtype: DType) bool {
    return switch (b_dtype) {
        .f32, .f16 => m == 1 and c_dtype == b_dtype,
        .q8_0 => matmul_routing.shouldUseQ8DirectMatvec(.{ .m = m, .n = 1, .k = 1 }),
        else => false,
    };
}

/// `C[m, n] = alpha * A[m, k] @ B[k, n] + beta * C` on row-major operands, A's rows
/// `lda` elements apart: any A and B `execMatMul` takes, and a C of f32, or of f16 where
/// `matvecRoute` holds. Threaded across the pool.
pub fn gemm2D(ctx: *MatMulExecCtx, scale: Scale, m: usize, n: usize, k: usize, lda: usize, c: []u8, a: []const u8, b: []const u8, b_dtype: DType, c_dtype: DType) ExecuteProgramError!void {
    if (m == 0 or n == 0) return;
    const groups = std.math.divCeil(usize, n, MATVEC_COLUMN_GROUP) catch unreachable;

    if (matvecRoute(m, b_dtype, c_dtype) and b_dtype != .q8_0) {
        // One row against a float B: the matvec kernels read column ranges of B in place.
        const Ctx = struct {
            mv: matvec_registry.Kernels,
            params: MatMulParams,
            f16: bool,
            c: []u8,
            a: []const u8,
            b: []const u8,

            fn run(x: @This(), lo: usize, hi: usize, _: usize) BackendError!void {
                const j0 = lo * MATVEC_COLUMN_GROUP;
                const cnt = @min(hi * MATVEC_COLUMN_GROUP, x.params.n) - j0;
                return if (x.f16) x.mv.matvec_f16_range(x.params, j0, cnt, x.c, x.a, x.b) else x.mv.matvec_f32_range(x.params, j0, cnt, x.c, x.a, x.b);
            }
        };
        const eb = b_dtype.info().block_bytes;
        const ctx2: Ctx = .{ .mv = ctx.matvec, .params = .{ .m = 1, .n = n, .k = k, .alpha = scale.alpha, .beta = scale.beta }, .f16 = b_dtype == .f16, .c = c, .a = a, .b = b };
        return exec_utils.parallelRange(BackendError, ctx.pool, ctx.thread_count, groups, MATVEC_COLUMN_GROUP * k * eb, ctx2, Ctx.run);
    }

    if (matvecRoute(m, b_dtype, c_dtype)) {
        // A few rows against a K-blocked q8 B: read B in place, column ranges per thread.
        const blk = b_dtype.info();
        const Ctx = struct {
            mv: matvec_registry.Kernels,
            m: usize,
            n: usize,
            k: usize,
            lda: usize,
            alpha: f32,
            beta: f32,
            block_bytes: usize,
            c: []u8,
            a: []const u8,
            b: []const u8,

            fn run(x: @This(), lo: usize, hi: usize, _: usize) BackendError!void {
                const j0 = lo * MATVEC_COLUMN_GROUP;
                const cnt = @min(hi * MATVEC_COLUMN_GROUP, x.n) - j0;
                const params: MatMulParams = .{ .m = x.m, .n = cnt, .k = x.k, .lda = x.lda, .ldb = x.n, .ldc = x.n, .alpha = x.alpha, .beta = x.beta };
                return x.mv.matvec_q8_0_kmajor(params, x.c[j0 * @sizeOf(f32) ..], x.a, x.b[j0 * x.block_bytes ..]);
            }
        };
        const ctx2: Ctx = .{ .mv = ctx.matvec, .m = m, .n = n, .k = k, .lda = lda, .alpha = scale.alpha, .beta = scale.beta, .block_bytes = blk.block_bytes, .c = c, .a = a, .b = b };
        const col_bytes = (k / blk.block_elems) * blk.block_bytes;
        return exec_utils.parallelRange(BackendError, ctx.pool, ctx.thread_count, groups, MATVEC_COLUMN_GROUP * col_bytes, ctx2, Ctx.run);
    }

    var plan = planGemm(ctx, scale, m, n, k, b_dtype, ctx.thread_count);
    plan.lda = lda;
    return runGemm(ctx, plan, c, a, b);
}

/// Whether a `MatMulNT` goes through the packed GEMM: a float `[N, K]` B with more
/// than one row of A. Packing a tile from B's rows costs what packing it from its
/// columns does, so this runs at `MatMul`'s speed; one row stays on the NT row-dot
/// kernel, which streams each row of B once and is faster there.
pub fn gemmTakesNT(store: tensor_store.TensorStore, s: executable.StepMatMulNT) ExecuteProgramError!bool {
    const b_meta = try store.meta(s.b);
    if (b_meta.dtype.info().is_quantized) return false;
    const c_meta = try store.meta(s.c);
    return !matvecRoute(rowsOf(c_meta), b_meta.dtype, c_meta.dtype);
}

/// `C = alpha * A @ Bᵀ + beta * C` for a float `[N, K]` B (see `gemmTakesNT`).
pub fn execMatMulNT(ctx: *MatMulExecCtx, s: executable.StepMatMulNT, store: tensor_store.TensorStore) ExecuteProgramError!void {
    const c_meta = try store.meta(s.c);
    const a_meta = try store.meta(s.a);
    const b_meta = try store.meta(s.b);
    const n: usize = b_meta.shape[0];
    const k: usize = b_meta.shape[1];
    const m = rowsOf(c_meta);
    if (a_meta.shape[a_meta.rank - 1] != k or c_meta.shape[c_meta.rank - 1] != n) return BackendError.InvalidArgument;

    const a_view = try store.acquireConst(s.a);
    defer store.releaseConst(a_view.token);
    const b_view = try store.acquireConst(s.b);
    defer store.releaseConst(b_view.token);
    const c_view = try store.acquireMut(s.c);
    defer store.releaseMut(c_view.token);
    if (m == 0 or n == 0) return;
    if (a_view.bytes.len < m * k * aBytes(b_meta.dtype) or b_view.bytes.len < n * k * b_meta.dtype.info().block_bytes or c_view.bytes.len < m * n * c_meta.dtype.info().block_bytes) return BackendError.InvalidArgument;

    var plan = planGemm(ctx, .{ .alpha = s.alpha, .beta = s.beta }, m, n, k, b_meta.dtype, ctx.thread_count);
    plan.b_rows = true;
    if (c_meta.dtype == .f32) return runGemm(ctx, plan, c_view.bytes, a_view.bytes, b_view.bytes);
    const wide: WideC = try .init(ctx, c_view.bytes, s.beta);
    defer wide.deinit(ctx);
    try runGemm(ctx, plan, std.mem.sliceAsBytes(wide.floats), a_view.bytes, b_view.bytes);
    try wide.store(ctx);
}

/// Rows of C: its leading dims folded into M.
fn rowsOf(c_meta: tensor_store.TensorMeta) usize {
    var m: usize = 1;
    for (c_meta.shape[0 .. c_meta.rank - 1]) |d| m *= d;
    return m;
}

fn runGemm(ctx: *MatMulExecCtx, plan: GemmPlan, c: []u8, a: []const u8, b: []const u8) ExecuteProgramError!void {
    const Job = struct {
        plan: GemmPlan,
        scratch: [][]align(32) u8,
        c: []u8,
        a: []const u8,
        b: []const u8,

        fn run(x: @This(), lo: usize, hi: usize, tid: usize) BackendError!void {
            for (lo..hi) |task| try gemmTask(x.plan, task, x.scratch[tid], x.c, x.a, x.b);
        }
    };
    const job: Job = .{ .plan = plan, .scratch = ctx.matmul_scratch, .c = c, .a = a, .b = b };
    // A task's weight is its multiply-adds, so a small GEMM stays on one thread.
    return exec_utils.parallelRange(BackendError, ctx.pool, ctx.thread_count, plan.tasks, plan.rows * plan.nc * plan.k, job, Job.run);
}

/// A blocked GEMM's grid: `row_groups x col_blocks` tasks, each a `rows x nc` block
/// of C that walks K in `kc` blocks.
const GemmPlan = struct {
    scale: Scale,
    mk: matmul_registry.F32Kernels,
    qk: matmul_q_registry.QuantKernels,
    b_dtype: DType,
    m: usize,
    n: usize,
    k: usize,
    kc: usize,
    nc: usize,
    rows: usize,
    row_groups: usize,
    tasks: usize,
    /// Elements between A's rows: `k` unless A is a strided view.
    lda: usize,
    /// B is a float `[N, K]` (a `MatMulNT`'s), packed from its rows.
    b_rows: bool = false,
};

/// Lay out `threads` tasks over C. B is packed once per row group and A once per
/// column block, so the grid balances the two: `col_blocks ~ sqrt(threads * n * cost / m)`,
/// with `cost` what packing a B element costs next to copying an A element (a q4
/// block is unpacked, a q8 one reordered, floats only copied).
fn planGemm(ctx: *MatMulExecCtx, scale: Scale, m: usize, n: usize, k: usize, b_dtype: DType, threads_in: usize) GemmPlan {
    const quant = b_dtype.info().is_quantized;
    const kc: usize = if (quant) ctx.matmul_q.default.tuning.kc else ctx.matmul_f32.tuning.kc;
    const nc_max: usize = if (quant) ctx.matmul_q.default.tuning.nc else ctx.matmul_f32.tuning.nc;
    const threads = @max(threads_in, 1);
    const cost: f64 = switch (b_dtype) {
        .q4_0 => 3.0,
        .q8_0 => 1.5,
        else => 1.0,
    };
    const ideal = @sqrt(@as(f64, @floatFromInt(threads)) * @as(f64, @floatFromInt(n)) * cost / @as(f64, @floatFromInt(m)));
    const max_blocks = std.math.divCeil(usize, n, MATVEC_COLUMN_GROUP) catch unreachable;
    const want_blocks = std.math.clamp(@as(usize, @intFromFloat(@round(ideal))), 1, max_blocks);
    const nc: usize = std.math.clamp(std.mem.alignForward(usize, std.math.divCeil(usize, n, want_blocks) catch unreachable, MATVEC_COLUMN_GROUP), MATVEC_COLUMN_GROUP, nc_max);
    const col_blocks = std.math.divCeil(usize, n, nc) catch unreachable;
    // Rows split only as far as the threads need, and never into slivers. Rounded
    // down: a grid a few tasks past a multiple of the threads idles most of them
    // through a second wave (36 tasks on 32 threads runs like 64).
    const min_rows: usize = 16;
    const want_groups = @max(@as(usize, 1), threads / col_blocks);
    const row_groups_max = @max(@as(usize, 1), m / min_rows);
    var rows = std.math.divCeil(usize, m, @min(want_groups, row_groups_max)) catch unreachable;
    rows = @max(rows, 1);
    const row_groups = std.math.divCeil(usize, m, rows) catch unreachable;
    return .{
        .scale = scale,
        .mk = ctx.matmul_f32,
        .qk = ctx.matmul_q.default,
        .b_dtype = b_dtype,
        .m = m,
        .n = n,
        .k = k,
        .lda = k,
        .kc = kc,
        .nc = nc,
        .rows = rows,
        .row_groups = row_groups,
        .tasks = col_blocks * row_groups,
    };
}

/// One task of `plan`: its `rows x nc` block of C, K walked in `kc` blocks -- each
/// B block packed straight from flat B, then the kernel run on strided A and C.
fn gemmTask(p: GemmPlan, task: usize, scratch: []align(32) u8, c: []u8, a: []const u8, b: []const u8) BackendError!void {
    const info = p.b_dtype.info();
    const j0 = (task / p.row_groups) * p.nc;
    const r0 = (task % p.row_groups) * p.rows;
    if (r0 >= p.m or j0 >= p.n) return;
    const nw = @min(p.nc, p.n - j0);
    const rw = @min(p.rows, p.m - r0);
    const c_blk = c[(r0 * p.n + j0) * @sizeOf(f32) ..];
    var pc: usize = 0;
    while (pc < p.k) : (pc += p.kc) {
        const kw = @min(p.kc, p.k - pc);
        const params: MatMulParams = .{ .m = rw, .n = nw, .k = kw, .lda = p.lda, .ldc = p.n, .alpha = p.scale.alpha, .beta = if (pc == 0) p.scale.beta else 1.0 };
        const a_blk = a[(r0 * p.lda + pc) * aBytes(p.b_dtype) ..];
        switch (p.b_dtype) {
            .q8_0, .q4_0 => {
                // K-blocked B: block row `pc / block_elems`, N blocks apart.
                const b_blk = b[((pc / info.block_elems) * p.n + j0) * info.block_bytes ..];
                if (p.b_dtype == .q8_0) try p.qk.pack_b_tile_q8_0(scratch, kw, nw, p.n, b_blk) else try p.qk.pack_b_tile_q4_0(scratch, kw, nw, p.n, b_blk);
                const view: matmul_q_registry.PackedBView = @alignCast(scratch[0..p.qk.packed_b_bytes]);
                try p.qk.matmul_packed_b(scratch, view, params, c_blk, a_blk);
            },
            .f32, .f16 => {
                const pb_bytes = p.mk.tuning.kc * p.mk.tuning.nc * @sizeOf(f32);
                if (p.b_rows) {
                    const pack = if (p.b_dtype == .f32) p.mk.pack_b_tile_rows else p.mk.pack_b_tile_rows_f16;
                    try pack(scratch, kw, nw, p.k, b[(j0 * p.k + pc) * info.block_bytes ..]);
                } else {
                    const b_blk = b[(pc * p.n + j0) * info.block_bytes ..];
                    if (p.b_dtype == .f32) {
                        try p.mk.pack_b_tile(scratch, kw, nw, p.n, b_blk);
                    } else {
                        const pb: []align(32) f32 = @alignCast(std.mem.bytesAsSlice(f32, scratch[0..pb_bytes]));
                        try p.mk.pack_b_tile_f16_to_packed_f32(pb, kw, nw, p.n, b_blk);
                    }
                }
                const view: []align(32) const f32 = @alignCast(std.mem.bytesAsSlice(f32, scratch[0..pb_bytes]));
                const matmul = if (p.b_dtype == .f32) p.mk.matmul_packed_b else p.mk.matmul_packed_b_f16;
                try matmul(scratch, view, params, c_blk, a_blk);
            },
            else => return BackendError.Unsupported,
        }
    }
}

// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
//! MatMulNT execution for the GPU backend:
//!   C[.., m, n] = alpha * sum_k A[.., m, k] * B[.., n, k]  +  beta * C[.., m, n]
//! with A and C in f32 and B in q8_0 or f32, or all in f16 (same contract as the CPU
//! executor in `backend/cpu/exec/matmul_nt.zig`). A B of one matrix past the binding
//! limit is chunked along N; each chunk writes its columns of the one C.
//!
//! A float B is a plain product over a B stored as rows, which `Matmul.run` takes. A
//! q8_0 one, always in this device's grouped order, runs on
//!   - a matvec per row of A (`kernels/matmul_nt_gemv.wgsl`, which dequantizes B in
//!     registers) for one row, the decode hot path, and for a B of one group of rows;
//!   - matrix tiles, dequantized as it is staged (`matmul_q8_mx16.zig` on 16x16 f16
//!     tiles, `matmul_q8_mx.zig` on 8x8 f32 ones), where the device has them;
//!   - the matvecs again for up to `GEMV_MAX_M` rows where it has not;
//!   - otherwise the f32 GEMM, over a B dequantized into a pooled f32 scratch first.
//!     Scratch is reused across chunks; the frame's compute-pass ordering serializes
//!     dequant(i+1) after gemm(i).
//! Every one of them does all batches in one dispatch, a workgroup z each.

const std = @import("std");
const types = @import("../../types.zig");
const wgpu = @import("../wgpu.zig");
const pipelines = @import("../pipelines.zig");
const context = @import("../context.zig");
const matmul_exec = @import("matmul.zig");
const matmul_q8_mx = @import("matmul_q8_mx.zig");
const matmul_q8_mx16 = @import("matmul_q8_mx16.zig");
const backend_mod = @import("../../backend.zig");
const tensor_store_mod = @import("../../../runtime/tensor_store.zig");
const executable = @import("../../../runtime/executable.zig");

const c = wgpu.c;
const fns = wgpu.fns; // runtime wgpu dispatch table (functions)
const Ctx = context.Ctx;
const Frame = @import("../frame.zig").Frame;
const ExecuteProgramError = backend_mod.ExecuteProgramError;
const KernelDesc = pipelines.KernelDesc;

const gemv_kernel: KernelDesc = .{ .name = "matmul_nt_gemv", .wgsl = @embedFile("../kernels/matmul_nt_gemv.wgsl") };
const dequant_kernel: KernelDesc = .{ .name = "dequant", .wgsl = @embedFile("../kernels/dequant.wgsl") };
const DEQUANT_WG: u32 = 64;
const Q8_BLOCK_ELEMS: u32 = 32;
const Q8_BLOCK_BYTES: u32 = 34;
/// Below this many workgroups, a matvec splits K 16 ways instead of 8, so a narrow
/// projection still occupies the GPU (whose core count WebGPU does not expose).
const GEMV_WIDE_BELOW_GROUPS: u32 = 64;
/// Up to this many rows of A, a product no tile kernel takes runs as one matvec per
/// row: B re-read per row still beats a GEMM whose tiles would be mostly empty rows.
/// Measured on an RTX 4080 (N=1024, K=4096): a matvec row costs ~9 us against ~670 us
/// for dequant-to-scratch + GEMM at any M <= 128. On matrix tiles a short block reads
/// the weight once for all its rows, and wins from two (M5's 8x8 f32 tiles, N=4096,
/// K=1024: 0.063 ms against 0.084 for two matvecs, 0.12 against 0.45 at M = 14; an RTX
/// 4080 Laptop's 16x16 f16 ones, N=1024, K=4096: a tie with two matvecs at M = 2, 0.027
/// against 0.114 ms for 16 at M = 16, and 0.042 against 0.54 for dequant + GEMM at
/// M = 48). Only a B of one group of rows is too narrow a block to pay: there the
/// matvecs win at any M (M5, N=1, K=4096: 0.04 against 0.13 ms at M = 32).
const GEMV_MAX_M: u32 = 32;

/// The grouping these kernels read fastest (`types.QuantBlockOrder`), which the
/// device reports so its weights are laid out for it.
pub const block_order: types.QuantBlockOrder = .lanes32x16;

/// Uniform params of every q8_0 product kernel; field order matches `struct Params` in
/// matmul_nt_gemv.wgsl, matmul_q8_mx.wgsl and matmul_q8_mx16.wgsl.
pub const Params = extern struct {
    m: u32,
    /// Rows of this chunk of B, the columns of C from `c_off` on.
    n: u32,
    k: u32,
    c_row: u32,
    c_off: u32,
    alpha: f32 = 1.0,
    beta: f32 = 0.0,
    /// Elements of A from one row to the next, and from one batch to the next.
    a_row: u32,
    a_batch: u32 = 0,
    /// Batch `z` of C, `m * c_row` elements after the one before it, reads batch
    /// `z / repeat % count` of an operand (`matmul.Batches`).
    a_count: u32 = 1,
    a_repeat: u32 = 1,
    /// 16-byte words of B from one matrix to the next.
    b_batch: u32 = 0,
    b_count: u32 = 1,
    b_repeat: u32 = 1,
    /// q8 blocks of K a split walks, and elements of C from one split's partials to
    /// the next's: `matmul_q8_mx16.zig` only.
    kb_split: u32 = 0,
    c_split: u32 = 0,
};

/// Field order matches `struct Params` in dequant.wgsl.
const DequantParams = extern struct { n: u32, k: u32, count: u32, _p0: u32 = 0 };

/// Run a `MatMulNT` step; a float product runs on `mm`.
pub fn exec(ctx: Ctx, frame: *Frame, s: executable.StepMatMulNT, mm: *matmul_exec.Matmul) ExecuteProgramError!void {
    const hs = ctx.store;
    const c_meta = hs.meta(s.c) catch return error.ExecutionFailed;
    const a_meta = hs.meta(s.a) catch return error.ExecutionFailed;
    const b_meta = hs.meta(s.b) catch return error.ExecutionFailed;

    const float: types.DType = if (b_meta.dtype == .f16) .f16 else .f32;
    if (c_meta.dtype != float or a_meta.dtype != float) return error.Unsupported;
    if (b_meta.dtype != float and (b_meta.dtype != .q8_0 or b_meta.block_order != block_order)) return error.Unsupported;
    if (a_meta.chunks != 1 or c_meta.chunks != 1) return error.Unsupported;
    const g = try matmul_exec.gemmShape(c_meta, a_meta, b_meta, s.a_strides, true);
    if (g.m == 0 or g.n == 0) return;
    // A tensor is chunked along its first axis, which is N only for a lone matrix.
    if (b_meta.chunks != 1 and b_meta.rank != 2) return error.Unsupported;

    const da = hs.acquireConst(s.a) catch return error.ExecutionFailed;
    defer hs.releaseConst(da.token);
    const dc = hs.acquireMut(s.c) catch return error.ExecutionFailed;
    defer hs.releaseMut(dc.token);
    if (!context.storageBindingFits(ctx, da.len) or !context.storageBindingFits(ctx, dc.len)) return error.Unsupported;

    var n0: usize = 0;
    for (0..b_meta.chunks) |chunk| {
        const db = hs.acquireChunkConst(s.b, chunk) catch return error.ExecutionFailed;
        defer hs.releaseConst(db.token);
        if (!context.storageBindingFits(ctx, db.len)) return error.Unsupported;
        var op: matmul_exec.Product = .{
            .a = ctx.devmem.bufferFor(da.handle).?,
            .a_len = da.len,
            .b = ctx.devmem.bufferFor(db.handle).?,
            .b_len = db.len,
            .c = ctx.devmem.bufferFor(dc.handle).?,
            .c_len = dc.len,
            .g = g,
            .c_row = g.n,
            .c_off = n0,
            .alpha = s.alpha,
            .beta = s.beta,
            .b_rows = true,
            .half = float == .f16,
        };
        if (b_meta.rank == 2) op.g.n = db.rows;
        n0 += op.g.n;
        if (b_meta.dtype == float) try mm.run(ctx, frame, op) else try runQuantB(ctx, frame, op, mm);
    }
    if (n0 != g.n) return error.Unsupported; // chunks did not cover B
}

/// Run `op` over a q8_0 B in `block_order`.
fn runQuantB(ctx: Ctx, frame: *Frame, op: matmul_exec.Product, mm: *matmul_exec.Matmul) ExecuteProgramError!void {
    const g = op.g;
    const n = try castU32(g.n);
    const k = try castU32(g.k);
    if (k % Q8_BLOCK_ELEMS != 0 or g.a_row % 4 != 0 or g.a_batch % 4 != 0) return error.Unsupported;
    const matrix_blocks = try castU32(@as(usize, k / Q8_BLOCK_ELEMS) * block_order.wholeGroups(n));
    if (@as(u64, matrix_blocks) * Q8_BLOCK_BYTES * g.b_from.count > op.b_len) return error.Unsupported;
    const batch = try castU32(g.batch);
    if (batch > context.MAX_GROUPS_PER_DIM) return error.Unsupported;

    const p: Params = .{
        .m = try castU32(g.m),
        .n = n,
        .k = k,
        .c_row = try castU32(op.c_row),
        .c_off = try castU32(op.c_off),
        .alpha = op.alpha,
        .beta = op.beta,
        .a_row = try castU32(g.a_row),
        .a_batch = try castU32(g.a_batch),
        .a_count = try castU32(g.a_from.count),
        .a_repeat = try castU32(g.a_from.repeat),
        .b_batch = matrix_blocks / 8 * (Q8_BLOCK_BYTES / 2), // blocks come in 32s
        .b_count = try castU32(g.b_from.count),
        .b_repeat = try castU32(g.b_from.repeat),
    };
    const bufs = [_]c.WGPUBuffer{ op.a, op.b, op.c };
    const sizes = [_]u64{ op.a_len, op.b_len, op.c_len };

    const limits = ctx.gpu.limits;
    const groups = context.ceilDiv(n, @intCast(block_order.groupRows()));
    if (p.m > 1 and groups > 1) {
        if (limits.matrix_f16 and matmul_q8_mx16.fits(limits, p)) return matmul_q8_mx16.record(ctx, frame, bufs, sizes, p, batch);
        if (limits.matrix_f32) return matmul_q8_mx.record(ctx, frame, bufs, sizes, p, batch);
    }
    if (p.m <= if (groups == 1) context.MAX_GROUPS_PER_DIM else GEMV_MAX_M) {
        if (groups > context.MAX_GROUPS_PER_DIM) return error.Unsupported;
        const wide = @as(u64, groups) * p.m * batch < GEMV_WIDE_BELOW_GROUPS;
        const built = try ctx.pipes.get(gemv_kernel, if (wide) "gemv_q8_wide" else "gemv_q8");
        return frame.recordCompute(built, &bufs, &sizes, std.mem.asBytes(&p), .{ groups, p.m, batch });
    }

    const bytes = @as(u64, k) * n * p.b_count * @sizeOf(f32);
    if (!context.storageBindingFits(ctx, bytes)) return error.Unsupported;
    const scratch = try ctx.scratch.ensure(ctx.gpu, bytes);
    const dp: DequantParams = .{ .n = n, .k = k, .count = try castU32(@as(usize, matrix_blocks) * p.b_count) };
    const dq_groups = @max(1, @min(context.ceilDiv(dp.count, DEQUANT_WG), context.MAX_GROUPS_1D));
    try frame.recordCompute(try ctx.pipes.get(dequant_kernel, "q8_to_f32"), &.{ op.b, scratch }, &.{ op.b_len, bytes }, std.mem.asBytes(&dp), .{ dq_groups, 1, 1 });
    var dense = op;
    dense.b = scratch;
    dense.b_len = bytes;
    dense.b_rows = false;
    return mm.runUntimed(ctx, frame, dense);
}

fn castU32(v: usize) ExecuteProgramError!u32 {
    return std.math.cast(u32, v) orelse error.Unsupported;
}

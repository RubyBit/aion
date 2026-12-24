// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
//! MatMulNT execution for the GPU backend:
//!   C[m, n] = alpha * sum_k A[m, k] * B[n, k]  +  beta * C[m, n]
//! with A [.., K] and C in f32 and B [N, K] in q8_0 or f32, or all in f16 (same contract as the CPU
//! executor in `backend/cpu/exec/matmul_nt.zig`). A B past the binding limit is
//! chunked along N; each chunk writes its columns of the one C.
//!
//! Two regimes, split on M:
//!   - small M (decode, streaming chunks; see `gemvMaxM`): bandwidth-bound matvec —
//!     `kernels/matmul_nt_gemv.wgsl` reads B once per row of A, dequantizing it in
//!     registers, one dispatch per row.
//!   - larger M (prefill; from two rows on matrix tiles). A q8_0 B in `lanes32x16` order runs on matrix tiles, dequantized
//!     as it is staged (`matmul_q8_mx16.zig` on 16x16 f16 tiles,
//!     `matmul_q8_mx.zig` on 8x8 f32 ones), where the device has them. Otherwise
//!     it is dequantized into a pooled f32 [K, n] scratch first, then the f32 GEMM
//!     runs on it. Scratch is reused across chunks; the frame's compute-pass ordering
//!     serializes dequant(i+1) after gemm(i).
//!
//! That is a q8_0 B. A float one is a plain product over a B stored as rows, which
//! `Matmul.run` takes, small M and large.
//!
//! q8_0 path requires K % 64 == 0 (whole word-aligned block pairs per row —
//! see the kernel headers); other shapes fall back to `error.Unsupported`.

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
const Q8_BLOCK_ELEMS: u32 = 32;
const Q8_BLOCK_BYTES: u32 = 34;
/// Rows per workgroup in the GEMV kernel — must match RPW in the WGSL.
const GEMV_RPW: u32 = 8;
/// Rows per group of a `lanes32x16` weight — must match L_W in the WGSL.
const LANES_W: u32 = 32;
/// Below this many workgroups, a `lanes32x16` GEMV splits K 16 ways instead of 8,
/// so a narrow projection still occupies the GPU (whose core count WebGPU does
/// not expose).
const LANES_WIDE_BELOW_GROUPS: u32 = 64;
/// Up to this many rows of A, a product runs as one GEMV per row: B re-read per
/// row still beats a GEMM whose tiles would be mostly empty rows. Measured on an
/// RTX 4080 (N=1024, K=4096): a GEMV row costs ~9 us against ~670 us for
/// dequant-to-scratch + GEMM at any M <= 128. On matrix tiles a short block reads
/// a `lanes32x16` weight once for all its rows, and wins from two (M5's 8x8 f32
/// tiles, N=4096, K=1024: 0.063 ms against 0.084 for two GEMVs, 0.12 against
/// 0.45 at M = 14; an RTX 4080 Laptop's 16x16 f16 ones, N=1024, K=4096: a tie
/// with two GEMVs at M = 2, 0.027 against 0.114 ms for 16 at M = 16, and 0.042
/// against 0.54 for dequant + GEMM at M = 48).
fn gemvMaxM(form: BForm, limits: wgpu.Limits) u32 {
    return switch (form) {
        .q8_lanes32x16 => if (limits.matrix_f32 or limits.matrix_f16) 1 else 32,
        .q8_pairs => 32,
    };
}

/// The grouping these kernels read fastest (`types.QuantBlockOrder`), which the
/// device reports so its weights are laid out for it.
pub const block_order: types.QuantBlockOrder = .lanes32x16;

/// How a q8_0 B's blocks are laid out, which picks the kernels that read it.
const BForm = enum { q8_pairs, q8_lanes32x16 };
const DEQUANT_WG: u32 = 64;

/// Field order matches `struct Params` in matmul_nt_gemv.wgsl.
const GemvParams = extern struct { k: u32, n: u32, b_wpr: u32, c_off: u32, alpha: f32, beta: f32, a_off: u32, _p0: u32 = 0 };
/// Field order matches `struct Params` in dequant.wgsl.
const DequantParams = extern struct { n: u32, k: u32, src_wpr: u32, dst_row: u32, count: u32, _p0: u32 = 0, _p1: u32 = 0, _p2: u32 = 0 };

pub const MatmulNt = struct {
    /// The GEMM path's f32 scratch holding one dequantized/transposed B chunk
    /// [K, n]: the running program's (see `Ctx.nt_scratch`).
    fn ensureScratch(_: *MatmulNt, ctx: Ctx, bytes: u64) ExecuteProgramError!c.WGPUBuffer {
        return ctx.nt_scratch.ensure(ctx.gpu, bytes);
    }

    pub fn exec(self: *MatmulNt, ctx: Ctx, frame: *Frame, s: executable.StepMatMulNT, mm: *matmul_exec.Matmul) ExecuteProgramError!void {
        const hs = ctx.store;
        const c_meta = hs.meta(s.c) catch return error.ExecutionFailed;
        const a_meta = hs.meta(s.a) catch return error.ExecutionFailed;
        const b_meta = hs.meta(s.b) catch return error.ExecutionFailed;

        const float: types.DType = if (b_meta.dtype == .f16) .f16 else .f32;
        if (c_meta.dtype != float or a_meta.dtype != float) return error.Unsupported;
        if (b_meta.dtype != .q8_0 and b_meta.dtype != float) return error.Unsupported;
        if (b_meta.rank != 2) return error.Unsupported;

        const k = std.math.cast(u32, b_meta.dtype.info().wholeBlocks(b_meta.shape[1])) orelse return error.Unsupported;
        const lanes = b_meta.block_order == block_order;
        if (b_meta.block_order != .row_major and !lanes) return error.Unsupported;
        // Row-major q8 rows are walked in word-aligned block pairs; `lanes32x16`
        // segments are aligned whatever K is.
        if (b_meta.dtype == .q8_0 and k % (if (lanes) Q8_BLOCK_ELEMS else 64) != 0) return error.Unsupported;
        if (a_meta.chunks != 1 or c_meta.chunks != 1) return error.Unsupported;
        const a_rank: usize = a_meta.rank;
        const c_rank: usize = c_meta.rank;
        if (a_rank == 0 or c_rank == 0 or a_meta.shape[a_rank - 1] != k) return error.Unsupported;
        var m_rows: usize = 1;
        for (a_meta.shape[0 .. a_rank - 1]) |d| m_rows *= d;
        var c_rows: usize = 1;
        for (c_meta.shape[0 .. c_rank - 1]) |d| c_rows *= d;
        const n_total = b_meta.shape[0];
        if (c_rows != m_rows or c_meta.shape[c_rank - 1] != n_total) return error.Unsupported;
        const m_total = std.math.cast(u32, m_rows) orelse return error.Unsupported;
        const c_row = std.math.cast(u32, n_total) orelse return error.Unsupported;
        if (m_total == 0) return;

        const da = ctx.store.acquireConst(s.a) catch return error.ExecutionFailed;
        defer hs.releaseConst(da.token);
        const dc = ctx.store.acquireMut(s.c) catch return error.ExecutionFailed;
        defer hs.releaseMut(dc.token);
        if (!context.storageBindingFits(ctx, da.len) or !context.storageBindingFits(ctx, dc.len)) return error.Unsupported;

        var n0: usize = 0;
        var chunk: usize = 0;
        const chunks = b_meta.chunks;
        while (chunk < chunks) : (chunk += 1) {
            const db = ctx.store.acquireChunkConst(s.b, chunk) catch return error.ExecutionFailed;
            defer hs.releaseConst(db.token);
            if (!context.storageBindingFits(ctx, db.len)) return error.Unsupported;
            const n_count = std.math.cast(u32, db.rows) orelse return error.Unsupported;
            const c_off = std.math.cast(u32, n0) orelse return error.Unsupported;
            n0 += n_count;

            if (b_meta.dtype == float) {
                try mm.run(ctx, frame, .{
                    .a = ctx.devmem.bufferFor(da.handle).?,
                    .a_len = da.len,
                    .b = ctx.devmem.bufferFor(db.handle).?,
                    .b_len = db.len,
                    .c = ctx.devmem.bufferFor(dc.handle).?,
                    .c_len = dc.len,
                    .g = .{ .m = m_total, .n = n_count, .k = k, .a_row = k },
                    .c_row = c_row,
                    .c_off = c_off,
                    .alpha = s.alpha,
                    .beta = s.beta,
                    .b_rows = true,
                    .half = float == .f16,
                });
                continue;
            }

            // B row size in u32 words ((K/32)*34 bytes; K%64==0 makes that
            // word-aligned).
            const b_row_bytes: u32 = (k / Q8_BLOCK_ELEMS) * Q8_BLOCK_BYTES;
            const b_wpr = b_row_bytes / 4;
            if (@as(u64, b_row_bytes) * n_count > db.len) return error.Unsupported;

            if (lanes and n_count % LANES_W != 0) return error.Unsupported;
            const form: BForm = if (lanes) .q8_lanes32x16 else .q8_pairs;
            const mx16: matmul_q8_mx16.Params = .{ .m = m_total, .n = n_count, .k = k, .c_row = c_row, .c_off = c_off, .alpha = s.alpha, .beta = s.beta };
            if (m_total <= gemvMaxM(form, ctx.gpu.limits)) {
                var row: u32 = 0;
                while (row < m_total) : (row += 1) {
                    try self.recordGemv(ctx, frame, s, da, db, dc, k, n_count, b_wpr, row * (k / 4), row * c_row + c_off, form);
                }
            } else if (form == .q8_lanes32x16 and ctx.gpu.limits.matrix_f16 and matmul_q8_mx16.fits(ctx.gpu.limits, mx16)) {
                try matmul_q8_mx16.record(ctx, frame, .{
                    ctx.devmem.bufferFor(da.handle).?,
                    ctx.devmem.bufferFor(db.handle).?,
                    ctx.devmem.bufferFor(dc.handle).?,
                }, .{ da.len, db.len, dc.len }, mx16);
            } else if (form == .q8_lanes32x16 and ctx.gpu.limits.matrix_f32 and matmul_q8_mx.fits(m_total, n_count, k)) {
                try matmul_q8_mx.record(ctx, frame, .{
                    ctx.devmem.bufferFor(da.handle).?,
                    ctx.devmem.bufferFor(db.handle).?,
                    ctx.devmem.bufferFor(dc.handle).?,
                }, .{ da.len, db.len, dc.len }, .{
                    .m = m_total,
                    .n = n_count,
                    .k = k,
                    .c_row = c_row,
                    .c_off = c_off,
                    .alpha = s.alpha,
                    .beta = s.beta,
                });
            } else {
                try self.recordDequantGemm(ctx, frame, s, mm, da, db, dc, m_total, c_row, c_off, k, n_count, b_wpr, form);
            }
        }
        if (n0 != n_total) return error.Unsupported; // chunks did not cover B
    }

    fn recordGemv(
        self: *MatmulNt,
        ctx: Ctx,
        frame: *Frame,
        s: executable.StepMatMulNT,
        da: anytype,
        db: anytype,
        dc: anytype,
        k: u32,
        n_count: u32,
        b_wpr: u32,
        a_off: u32,
        c_off: u32,
        form: BForm,
    ) ExecuteProgramError!void {
        _ = self;
        const groups = switch (form) {
            .q8_lanes32x16 => n_count / LANES_W,
            else => context.ceilDiv(n_count, GEMV_RPW),
        };
        if (groups > context.MAX_GROUPS_PER_DIM) return error.Unsupported;
        const entry: [:0]const u8 = switch (form) {
            .q8_pairs => "gemv_q8",
            .q8_lanes32x16 => if (groups < LANES_WIDE_BELOW_GROUPS) "gemv_q8_lanes32x16_wide" else "gemv_q8_lanes32x16",
        };
        const built = try ctx.pipes.get(gemv_kernel, entry);
        const bufs = [_]c.WGPUBuffer{
            ctx.devmem.bufferFor(da.handle).?,
            ctx.devmem.bufferFor(db.handle).?,
            ctx.devmem.bufferFor(dc.handle).?,
        };
        const sizes = [_]u64{ da.len, db.len, dc.len };
        const params: GemvParams = .{ .k = k, .n = n_count, .b_wpr = b_wpr, .c_off = c_off, .alpha = s.alpha, .beta = s.beta, .a_off = a_off };
        try frame.recordCompute(built, &bufs, &sizes, std.mem.asBytes(&params), .{ groups, 1, 1 });
    }

    fn recordDequantGemm(
        self: *MatmulNt,
        ctx: Ctx,
        frame: *Frame,
        s: executable.StepMatMulNT,
        mm: *matmul_exec.Matmul,
        da: anytype,
        db: anytype,
        dc: anytype,
        m: u32,
        c_row: u32,
        c_off: u32,
        k: u32,
        n_count: u32,
        b_wpr: u32,
        form: BForm,
    ) ExecuteProgramError!void {
        // 1) Dequantize the B chunk into scratch as f32 [K, n_count].
        const scratch_bytes = @as(u64, k) * n_count * 4;
        if (!context.storageBindingFits(ctx, scratch_bytes)) return error.Unsupported;
        const scratch = try self.ensureScratch(ctx, scratch_bytes);

        const count: u32 = switch (form) {
            .q8_pairs => n_count * (k / 64),
            .q8_lanes32x16 => n_count * (k / Q8_BLOCK_ELEMS),
        };
        const dq_built = try ctx.pipes.get(dequant_kernel, switch (form) {
            .q8_pairs => "q8_nt_to_f32t",
            .q8_lanes32x16 => "q8_lanes32x16_to_f32t",
        });
        const dq_bufs = [_]c.WGPUBuffer{ ctx.devmem.bufferFor(db.handle).?, scratch };
        const dq_sizes = [_]u64{ db.len, scratch_bytes };
        const dq_params: DequantParams = .{ .n = n_count, .k = k, .src_wpr = b_wpr, .dst_row = n_count, .count = count };
        const dq_groups = @max(1, @min(context.ceilDiv(count, DEQUANT_WG), context.MAX_GROUPS_1D));
        try frame.recordCompute(dq_built, &dq_bufs, &dq_sizes, std.mem.asBytes(&dq_params), .{ dq_groups, 1, 1 });

        // 2) Run the f32 GEMM over [M, K] @ scratch[K, n_count] -> C[:, c_off ..].
        try mm.runUntimed(ctx, frame, .{
            .a = ctx.devmem.bufferFor(da.handle).?,
            .a_len = da.len,
            .b = scratch,
            .b_len = scratch_bytes,
            .c = ctx.devmem.bufferFor(dc.handle).?,
            .c_len = dc.len,
            .g = .{ .m = m, .n = n_count, .k = k, .a_row = k },
            .c_row = c_row,
            .c_off = c_off,
            .alpha = s.alpha,
            .beta = s.beta,
        });
    }
};

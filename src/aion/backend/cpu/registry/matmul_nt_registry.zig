// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");
const builtin = @import("builtin");
const types = @import("../../types.zig");
const matmul_nt = @import("../kernels/matmul_nt.zig");
const matmul_nt_q = @import("../kernels/matmul_nt_q.zig");
const matmul_q8_sme = @import("../kernels/matmul_q8_sme.zig");
const q8_dot = @import("../kernels/q8_dot.zig");
const cpuid = @import("../tuning/cpuid.zig");
const cpu_target = @import("cpu_target.zig");

/// Tuning metadata for native-transposed GEMM kernels (`A[M,K] @ B[N,K]^T`).
///
/// Unlike packed GEMM, this path does not own KC/MC/NC cache-blocking knobs because
/// B is already row-contiguous in the access order consumed by the kernel. The values
/// here describe the SIMD shape selected for the CPU target and leave room for future
/// NT-specific blocking/prefetch tuning without coupling this registry to packed GEMM.
pub const Tuning = matmul_nt.Tuning;

/// One column block of `C = alpha * A @ B^T + beta * C`, with A `[m, k]` and B
/// `[n, k]`, all f32 or all f16 (row-major over K, i.e. already transposed w.r.t. a standard matmul).
/// No pack step: B's rows are already in the access order the kernel wants.
///
/// The slices are the block, not the whole matrix — the caller (`exec/matmul_nt.zig`)
/// splits N into column chunks and hands each worker `b_bytes`/`c_bytes` for its own,
/// so `params.n` is that chunk's column count and there is no column offset in the
/// ABI. `params.ldc` is C's row stride (defaulting to `params.n`).
pub const MatMulNtFn = *const fn (
    params: types.MatMulParams,
    c_bytes: []u8,
    a_bytes: []const u8,
    b_bytes: []const u8,
) types.BackendError!void;

/// Same contract as `MatMulNtFn`, with B a `[n, k]` q8_0 weight and A already
/// prepared by the kernel, shared read-only across N tiles.
pub const Q8Kernel = matmul_nt.Q8Kernel;

pub const Kernels = struct {
    tuning: Tuning,

    matmul_f32: MatMulNtFn,
    matmul_f16: MatMulNtFn,
    /// One kernel per block order, since the order is a property of the weight.
    matmul_q8_0: std.EnumArray(types.QuantBlockOrder, Q8Kernel),
    /// The outer-product kernel, on tiers that have one.
    matmul_q8_0_sme: ?Q8Kernel,

    /// The kernel for `m x n` products with a weight stored in `order`, of `work`
    /// multiply-adds in all for each thread.
    pub fn q8Kernel(self: *const Kernels, order: types.QuantBlockOrder, m: usize, n: usize, work: usize) Q8Kernel {
        if (self.matmul_q8_0_sme) |sme| {
            if (order == matmul_q8_sme.BLOCK_ORDER and matmul_q8_sme.pays(m, n, work)) return sme;
        }
        return self.matmul_q8_0.get(order);
    }
};

pub const VariantId = cpu_target.SimdWidth;

pub const Candidate = struct {
    id: VariantId,
    kernels: Kernels,
};

fn kernelsFor(comptime t: Tuning) Kernels {
    const Float = matmul_nt.Kernel(t);
    const Q8_0 = matmul_nt_q.Kernel(t);
    return .{
        .tuning = t,
        .matmul_f32 = Float.matmulNtF32,
        .matmul_f16 = Float.matmulNtF16,
        .matmul_q8_0 = q8Kernels(Q8_0),
        .matmul_q8_0_sme = if (matmul_q8_sme.compiledFor()) matmul_q8_sme.kernel(Q8_0.matmulNtQ8_0(matmul_q8_sme.BLOCK_ORDER)) else null,
    };
}

fn q8Kernels(comptime Q8_0: type) std.EnumArray(types.QuantBlockOrder, Q8Kernel) {
    var out: std.EnumArray(types.QuantBlockOrder, Q8Kernel) = undefined;
    inline for (comptime std.enums.values(types.QuantBlockOrder)) |order| out.set(order, Q8_0.matmulNtQ8_0(order));
    return out;
}

fn candidateFor(comptime id: VariantId, comptime dot_enc: q8_dot.DotEnc) Candidate {
    const lanes = id.f32Lanes();
    return .{ .id = id, .kernels = kernelsFor(.{ .lanes = lanes, .nr = 2 * lanes, .dot_enc = dot_enc }) };
}

/// The kernels at `target`'s width, with its byte dot for q8.
pub fn selectForTarget(comptime target: cpu_target.Target) Candidate {
    return candidateFor(target.simd_width, comptime cpu_target.emittable(target.int8_dot));
}

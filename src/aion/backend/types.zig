// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");

pub const BackendKind = enum(u9) {
    cpu,
    cuda,
    metal,
    vulkan, // I guess with compute shaders
    /// Portable GPU backend over WebGPU (wgpu-native): runs on D3D12/Metal/Vulkan.
    webgpu,
};

pub const BackendCaps = bitpack struct(u64) {
    simd: bool = false,
    threads: bool = false,
    fp16: bool = false,
    int8: bool = false,
    quant_q8: bool = false,

    // can implement strided (enables whether to pack/unpack nodes)
    strided_copy: bool = false,

    _pad: u58 = 0, // future additions
};

pub const BackendError = error{ Unsupported, InvalidArgument, ExecutionFailed };

/// The codes are what model files and the C API store, so a dtype keeps its own.
/// 3 is free.
pub const DType = enum(u8) {
    f32 = 0,
    f16 = 1,
    i8 = 2,
    q8_0 = 4,
    /// Signed 32-bit integer (e.g. token/position indices).
    i32 = 5,

    pub fn info(self: DType) DTypeInfo {
        return switch (self) {
            .f32 => .{ .block_elems = 1, .block_bytes = 4, .is_quantized = false },
            .f16 => .{ .block_elems = 1, .block_bytes = 2, .is_quantized = false },
            .i8 => .{ .block_elems = 1, .block_bytes = 1, .is_quantized = false },
            // A block: an f16 scale, then its 32 values as i8.
            .q8_0 => .{ .block_elems = 32, .block_bytes = 34, .is_quantized = true },
            .i32 => .{ .block_elems = 1, .block_bytes = 4, .is_quantized = false },
        };
    }

    pub fn isScalar(self: DType) bool {
        return !self.info().is_quantized;
    }
};

/// Describes the memory layout of a dtype (scalar or block-quantized).
///
/// A quantized run whose length is not a multiple of `block_elems` still takes whole
/// blocks: the last one is filled up with zeros. Shapes always say the real length;
/// `blocks` and `wholeBlocks` say what it occupies.
pub const DTypeInfo = struct {
    /// Number of logical elements per block (1 for scalar types).
    block_elems: usize,
    /// Bytes per block.
    block_bytes: usize,
    /// True for quantized (block-based) types.
    is_quantized: bool,

    /// Blocks a run of `elems` elements takes.
    pub fn blocks(self: DTypeInfo, elems: usize) usize {
        return std.math.divCeil(usize, elems, self.block_elems) catch unreachable;
    }

    /// `elems` with the last block filled up: `elems` itself for a scalar type.
    pub fn wholeBlocks(self: DTypeInfo, elems: usize) usize {
        return self.blocks(elems) * self.block_elems;
    }
};

pub const Layout = struct {
    rank: u8,
    shape: []const usize, // length = rank
    strides_bytes: []const isize, // length = rank (bytes should be non-negative for v0)

    pub fn validate(self: Layout) BackendError!void {
        if (self.shape.len != self.rank) return BackendError.InvalidArgument;
        if (self.strides_bytes.len != self.rank) return BackendError.InvalidArgument;

        var i: usize = 0;
        while (i < @as(usize, self.rank)) : (i += 1) {
            // v0: reject negative strides
            if (self.strides_bytes[i] < 0) return BackendError.InvalidArgument;
        }
    }
};

pub const BufferViewConst = struct { bytes: []const u8, dtype: DType, layout: Layout };

pub const BufferViewMut = struct {
    bytes: []u8,
    dtype: DType,
    layout: Layout,
};

/// A binary elementwise op. The ids are stored in packages, so they are explicit.
pub const ElemwiseBinaryOp = enum(u8) {
    add = 0,
    sub = 1,
    mul = 2,
    /// Integer division truncates, and dividing by zero gives zero.
    div = 3,
    /// Comparisons take two operands of one dtype and write i32 1 or 0.
    eq = 4,
    ne = 5,
    lt = 6,
    gt = 7,
    le = 8,
    ge = 9,
    // 10 was `gate`, an activation fused into a multiply. That is a step the
    // compiler forms (`executable.MapOp.gate`), never something a graph says.
    max = 11,
    min = 12,

    pub fn isComparison(self: ElemwiseBinaryOp) bool {
        return switch (self) {
            .eq, .ne, .lt, .gt, .le, .ge => true,
            else => false,
        };
    }
};

/// A unary elementwise op, over f32 or f16. The ids are stored in packages.
///
/// The activations (gelu, silu, sigmoid, tanh) use aion's fast approximations,
/// identical on every backend; the math functions use each platform's own.
pub const UnaryOp = enum(u8) {
    relu = 0,
    gelu = 1,
    silu = 2,
    sigmoid = 3,
    tanh = 4,
    sqrt = 5,
    /// Natural logarithm.
    log = 6,
    exp = 7,
    abs = 8,
    sin = 9,
    cos = 10,
    /// To the nearest integer, halves to the even one.
    round = 11,
    floor = 12,
};

/// A reduction. `mean` takes floats only; `max` and `min` of floats follow the
/// platform's handling of NaN.
pub const ReduceOp = enum(u8) {
    sum = 0,
    mean = 1,
    max = 2,
    min = 3,
};

pub const PadMode = enum(u8) {
    zero,
    reflect,
};

/// How an `[n, k]` q8_0 tensor's blocks are laid out.
///
/// `row_major` is the plain contract: one row is an unbroken run of
/// `cols / 32` 34-byte blocks. `lanes*` groups `W` rows so an integer dot's `W`
/// output lanes are `W` rows at once: for each block index, the group holds its
/// `W` f16 scales, then the 32 quantized values in chunks, each chunk with its
/// `W` rows side by side. One `W`-lane dot then covers `W` rows and the scaling
/// after it is paid once per block for all of them, not once per row. `W` is
/// whatever the target's kernel reads best — a CPU's dot lane count, a GPU's 32
/// threads. A chunk is 4 bytes, what an integer dot takes per lane, except in
/// `lanes32x16`: a GPU thread owns a row there, and streams best in 16-byte
/// loads. The blocks' bytes are unchanged, only placed.
pub const QuantBlockOrder = enum(u8) {
    row_major,
    lanes4,
    lanes8,
    lanes16,
    lanes32,
    lanes32x16,

    pub const BLOCK_BYTES: usize = 34;
    const QUANT_BYTES: usize = 32;

    /// Bytes of one row's quants per chunk.
    pub fn chunkBytes(self: QuantBlockOrder) usize {
        return if (self == .lanes32x16) 16 else 4;
    }

    /// Rows per group: one for `row_major`.
    pub fn groupRows(self: QuantBlockOrder) usize {
        return switch (self) {
            .row_major => 1,
            .lanes4 => 4,
            .lanes8 => 8,
            .lanes16 => 16,
            .lanes32, .lanes32x16 => 32,
        };
    }

    /// `rows` with the last group filled up: the rows a tensor in this order stores.
    /// The ones past its shape are zeros, which a kernel computes and does not write.
    pub fn wholeGroups(self: QuantBlockOrder, rows: usize) usize {
        return std.mem.alignForward(usize, rows, self.groupRows());
    }

    /// The order grouping `rows` rows, if there is one.
    pub fn withGroup(rows: usize) ?QuantBlockOrder {
        return switch (rows) {
            1 => .row_major,
            4 => .lanes4,
            8 => .lanes8,
            16 => .lanes16,
            32 => .lanes32,
            else => null,
        };
    }

    /// Byte offset, inside the tensor, of the group segment holding row `r`'s
    /// block `kb`, for rows of `blocks` blocks. A segment is `groupRows()` blocks.
    fn segment(self: QuantBlockOrder, blocks: usize, r: usize, kb: usize) usize {
        const g = self.groupRows();
        return ((r / g) * blocks + kb) * g * BLOCK_BYTES;
    }

    /// Offset of row `r`'s block `kb` scale.
    pub fn scaleAt(self: QuantBlockOrder, blocks: usize, r: usize, kb: usize) usize {
        return self.segment(blocks, r, kb) + (r % self.groupRows()) * 2;
    }

    /// Offset of row `r`'s block `kb` values in chunk `chunk`, which holds
    /// `chunkBytes()` of them from `chunk * chunkBytes()`.
    pub fn chunkAt(self: QuantBlockOrder, blocks: usize, r: usize, kb: usize, chunk: usize) usize {
        const g = self.groupRows();
        return self.segment(blocks, r, kb) + 2 * g + (chunk * g + r % g) * self.chunkBytes();
    }

    /// Write a whole 34-byte block to its place in `bytes`.
    pub fn storeBlock(self: QuantBlockOrder, bytes: []u8, blocks: usize, r: usize, kb: usize, block: []const u8) void {
        const cb = self.chunkBytes();
        @memcpy(bytes[self.scaleAt(blocks, r, kb)..][0..2], block[0..2]);
        for (0..QUANT_BYTES / cb) |c| @memcpy(bytes[self.chunkAt(blocks, r, kb, c)..][0..cb], block[2 + c * cb ..][0..cb]);
    }

    /// Read a whole 34-byte block back out of `bytes`.
    pub fn loadBlock(self: QuantBlockOrder, bytes: []const u8, blocks: usize, r: usize, kb: usize, block: []u8) void {
        const cb = self.chunkBytes();
        @memcpy(block[0..2], bytes[self.scaleAt(blocks, r, kb)..][0..2]);
        for (0..QUANT_BYTES / cb) |c| @memcpy(block[2 + c * cb ..][0..cb], bytes[self.chunkAt(blocks, r, kb, c)..][0..cb]);
    }
};

pub const MatMulParams = struct {
    /// C[M,N] = α(A[M,K] @ B[K,N]) + βC
    m: usize,
    n: usize,
    k: usize,

    /// Leading dimension (row stride) of C. If 0, defaults to n.
    ldc: usize = 0,
    /// Row stride of A, in elements. If 0, defaults to k.
    lda: usize = 0,
    /// Row stride of B -- elements for scalar B, blocks for a K-blocked quantized
    /// B. If 0, defaults to n.
    ldb: usize = 0,

    alpha: f32 = 1.0,
    beta: f32 = 0.0,
};

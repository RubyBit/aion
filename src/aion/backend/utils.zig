// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");
const types = @import("types.zig");

const BackendError = types.BackendError;
const DType = types.DType;
const Layout = types.Layout;
const MatMulParams = types.MatMulParams;

/// Bytes of the packed row-major layout of a `dtype` tensor of `shape`, whose blocks
/// run along `quant_axis` (ignored for a scalar dtype).
pub fn packedBytes(dtype: DType, shape: []const usize, quant_axis: usize) BackendError!usize {
    const info = dtype.info();
    var bytes: usize = info.block_bytes;
    for (shape, 0..) |d, axis| {
        const n = if (axis == quant_axis) info.blocks(d) else d;
        bytes = std.math.mul(usize, bytes, n) catch return BackendError.InvalidArgument;
    }
    return bytes;
}

/// Returns the number of logical elements described by `shape`.
/// Errors on overflow.
pub fn elemCount(shape: []const usize) BackendError!usize {
    var count: usize = 1;
    for (shape) |d| {
        count = std.math.mul(usize, count, d) catch return BackendError.InvalidArgument;
    }
    return count;
}

pub fn requireSameShape(a: Layout, b: Layout) BackendError!void {
    if (a.rank != b.rank) return BackendError.InvalidArgument;
    if (a.shape.len != b.shape.len) return BackendError.InvalidArgument;

    var i: usize = 0;
    while (i < a.shape.len) : (i += 1) {
        if (a.shape[i] != b.shape[i]) return BackendError.InvalidArgument;
    }
}

pub fn requireMatMulShapes(params: MatMulParams, c: Layout, a: Layout, b: Layout) BackendError!void {
    // v0: matmul is only defined for rank-2 packed tensors.
    if (a.rank != 2 or b.rank != 2 or c.rank != 2) return BackendError.InvalidArgument;
    if (a.shape.len != 2 or b.shape.len != 2 or c.shape.len != 2) return BackendError.InvalidArgument;

    if (a.shape[0] != params.m or a.shape[1] != params.k) return BackendError.InvalidArgument;
    if (b.shape[0] != params.k or b.shape[1] != params.n) return BackendError.InvalidArgument;
    if (c.shape[0] != params.m or c.shape[1] != params.n) return BackendError.InvalidArgument;
}

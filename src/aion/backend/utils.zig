// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");
const types = @import("types.zig");

const BackendError = types.BackendError;
const DType = types.DType;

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

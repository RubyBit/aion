// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! Where a tensor's bytes go.
//!
//! A tensor is one row-major buffer. The only exception is a device, which can
//! bind at most so many bytes to one shader: a tensor past that is split along
//! dim 0 into chunks of whole rows, each its own device buffer. Everything here is
//! a pure function of dtype, shape, block axis and that limit, so a tensor's
//! chunking never needs to be chosen, stored in a file, or changed.

const std = @import("std");
const types = @import("../backend/types.zig");
const utils = @import("../backend/utils.zig");
const max_rank = @import("../runtime/tensor_store.zig").max_rank;

/// A tensor is only cut between groups of this many rows: the GPU's grouped q8
/// order (`types.QuantBlockOrder`) interleaves 32 rows, and a cut inside a group
/// would split it across two buffers. It is also a whole block of the rarer q8
/// weight blocked along dim 0. Other tensors follow the same rule.
pub const CHUNK_GRANULE: usize = 32;

/// Rows of dim 0 in each chunk of a `dtype` tensor of `shape` (blocked along
/// `quant_axis`) on a device that binds at most `max_binding_bytes`; 0 means no
/// limit. The whole extent when the tensor fits, which is almost always.
pub fn chunkRows(dtype: types.DType, shape: []const usize, quant_axis: u8, max_binding_bytes: u64) usize {
    if (shape.len == 0) return 0;
    const rows = shape[0];
    if (max_binding_bytes == 0) return rows;
    // Bytes of one granule of dim 0.
    var granule: [max_rank]usize = undefined;
    if (shape.len > max_rank) return rows;
    @memcpy(granule[0..shape.len], shape);
    granule[0] = CHUNK_GRANULE;
    const granule_bytes = utils.packedBytes(dtype, granule[0..shape.len], quant_axis) catch return @min(rows, CHUNK_GRANULE);
    // 3/4 of the limit leaves headroom for allocation rounding and other bindings.
    const budget: u64 = max_binding_bytes / 4 * 3;
    if (granule_bytes == 0) return rows;
    const granules: usize = @intCast(@min(budget / granule_bytes, rows));
    return @min(rows, @max(1, granules) * CHUNK_GRANULE);
}

test "a tensor that fits is one chunk; one that does not splits on dim 0 by whole granules" {
    try std.testing.expectEqual(@as(usize, 1000), chunkRows(.f32, &.{ 1000, 64 }, 0, 0));
    try std.testing.expectEqual(@as(usize, 1000), chunkRows(.f32, &.{ 1000, 64 }, 0, 1 << 30));
    // 64 f32 = 256 B a row, 8 KiB a granule; a 64 KiB limit budgets 48 KiB = 6 granules.
    try std.testing.expectEqual(@as(usize, 192), chunkRows(.f32, &.{ 1000, 64 }, 0, 64 << 10));
    // q8 blocked along dim 0: a granule is one block row of 34-byte blocks.
    const q8_rows = chunkRows(.q8_0, &.{ 4096, 1024 }, 0, 1 << 20);
    try std.testing.expect(q8_rows % 32 == 0 and q8_rows < 4096);
    try std.testing.expect(q8_rows / 32 * 1024 * 34 <= (1 << 20) / 4 * 3);
    // Never below one granule, even past the limit.
    try std.testing.expectEqual(@as(usize, 32), chunkRows(.f32, &.{ 1000, 1 << 20 }, 0, 1 << 20));
}

// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");

pub const Error = error{ RankMismatch, EmptyDimension, InvalidKernel, InvalidStride, InvalidDilation, InvalidPadding, ShapeOverflow, EmptyOutput };

/// What a pooling window becomes. The ids are stored in packages.
pub const PoolKind = enum(u8) {
    /// The largest element. Padding never wins; a NaN does.
    max = 0,
    /// The mean, with padding counted as zeros.
    avg = 1,
    /// The mean of the elements inside the input alone.
    avg_unpadded = 2,
};

/// NHWC pooling, shared by inference, lowering, and execution.
pub const Pool2D = struct {
    kind: PoolKind = .max,
    kernel_h: usize,
    kernel_w: usize,
    stride_h: usize = 1,
    stride_w: usize = 1,
    dilation_h: usize = 1,
    dilation_w: usize = 1,
    pad_top: usize = 0,
    pad_bottom: usize = 0,
    pad_left: usize = 0,
    pad_right: usize = 0,
    ceil_mode: bool = false,

    pub fn output(self: Pool2D, shape: []const usize) Error![4]usize {
        if (shape.len != 4) return error.RankMismatch;
        if (shape[0] == 0 or shape[3] == 0) return error.EmptyDimension;
        return .{ shape[0], try extent(shape[1], self.kernel_h, self.stride_h, self.dilation_h, self.pad_top, self.pad_bottom, self.ceil_mode), try extent(shape[2], self.kernel_w, self.stride_w, self.dilation_w, self.pad_left, self.pad_right, self.ceil_mode), shape[3] };
    }
};

/// Where one window's taps land along an axis of the input.
pub const Taps = struct {
    /// The input index of the first tap inside the input, `len` of which are.
    first: usize,
    len: usize,
    /// The taps an `avg` divides by: those on the input or its padding. Only a
    /// `ceil_mode` window reaches past both.
    padded: usize,

    /// Window `i` along an axis of `input` elements.
    pub fn at(i: usize, input: usize, kernel: usize, stride: usize, dilation: usize, before: usize, after: usize) Taps {
        // Positions count from the start of the padding.
        const start = i * stride;
        const skipped = tapsBefore(start, before, dilation, kernel);
        const end = tapsBefore(start, before + input, dilation, kernel);
        return .{
            .first = start + skipped * dilation -| before,
            .len = end - skipped,
            .padded = tapsBefore(start, before + input + after, dilation, kernel),
        };
    }

    /// How many of `kernel` taps, `dilation` apart from `start`, come before `limit`.
    fn tapsBefore(start: usize, limit: usize, dilation: usize, kernel: usize) usize {
        return @min(kernel, std.math.divCeil(usize, limit -| start, dilation) catch unreachable);
    }
};

pub fn extent(input: usize, kernel: usize, stride: usize, dilation: usize, before: usize, after: usize, ceil_mode: bool) Error!usize {
    if (input == 0) return error.EmptyDimension;
    if (kernel == 0) return error.InvalidKernel;
    if (stride == 0) return error.InvalidStride;
    if (dilation == 0) return error.InvalidDilation;
    const effective = std.math.add(usize, std.math.mul(usize, kernel - 1, dilation) catch return error.ShapeOverflow, 1) catch return error.ShapeOverflow;
    if (before >= effective or after >= effective) return error.InvalidPadding;
    const padded = std.math.add(usize, std.math.add(usize, input, before) catch return error.ShapeOverflow, after) catch return error.ShapeOverflow;
    // Signed arithmetic allows a final partial window in ceil mode.
    const delta = @as(i128, @intCast(padded)) - @as(i128, @intCast(effective));
    const st: i128 = @intCast(stride);
    var out = @divFloor(delta + (if (ceil_mode) st - 1 else 0), st) + 1;
    if (ceil_mode and out > 0 and (out - 1) * st >= input + before) out -= 1;
    if (out <= 0) return error.EmptyOutput;
    return std.math.cast(usize, out) orelse error.ShapeOverflow;
}

test "a window's taps inside the input, and those an average counts" {
    // Input 0..5 with one element of padding each side, windows of 3 by strides of 2.
    try std.testing.expectEqual(Taps{ .first = 0, .len = 2, .padded = 3 }, Taps.at(0, 5, 3, 2, 1, 1, 1));
    try std.testing.expectEqual(Taps{ .first = 1, .len = 3, .padded = 3 }, Taps.at(1, 5, 3, 2, 1, 1, 1));
    try std.testing.expectEqual(Taps{ .first = 3, .len = 2, .padded = 3 }, Taps.at(2, 5, 3, 2, 1, 1, 1));
    // A partial ceil-mode window, past the padding as well.
    try std.testing.expectEqual(Taps{ .first = 4, .len = 1, .padded = 1 }, Taps.at(2, 5, 2, 2, 1, 0, 0));
    // Dilated taps that start in the padding, and ones that miss the input.
    try std.testing.expectEqual(Taps{ .first = 1, .len = 2, .padded = 3 }, Taps.at(0, 5, 3, 1, 2, 1, 1));
    try std.testing.expectEqual(@as(usize, 0), Taps.at(0, 1, 2, 1, 2, 1, 1).len);
}

test "pooling window floor, ceil, dilation, padding, and invalid geometry" {
    try std.testing.expectEqual(@as(usize, 4), try extent(14, 3, 3, 1, 0, 0, false));
    try std.testing.expectEqual(@as(usize, 5), try extent(14, 3, 3, 1, 0, 0, true));
    try std.testing.expectEqual(@as(usize, 2), try extent(3, 2, 2, 1, 0, 1, true));
    try std.testing.expectEqual(@as(usize, 3), try extent(5, 2, 1, 2, 0, 0, false));
    try std.testing.expectError(error.InvalidKernel, extent(5, 0, 1, 1, 0, 0, false));
    try std.testing.expectError(error.InvalidStride, extent(5, 2, 0, 1, 0, 0, false));
    try std.testing.expectError(error.EmptyOutput, extent(1, 3, 1, 1, 0, 0, false));
}

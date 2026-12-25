// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");

const dim_mod = @import("dim.zig");
const Dim = dim_mod.Dim;
const Shape = dim_mod.Shape;

pub const Error = error{ RankMismatch, EmptyDimension, InvalidKernel, InvalidStride, InvalidDilation, InvalidPadding, EmptyOutput } || dim_mod.Error;

/// What a pooling window becomes. The ids are stored in packages.
pub const PoolKind = enum(u8) {
    /// The largest element. Padding never wins; a NaN does.
    max = 0,
    /// The mean, with padding counted as zeros.
    avg = 1,
    /// The mean of the elements inside the input alone.
    avg_unpadded = 2,
};

/// NHWC pooling.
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

    pub fn output(self: Pool2D, dims: *dim_mod.Table, input: Shape) Error!Shape {
        if (input.rank != 4) return error.RankMismatch;
        const axes = [2]Axis{
            .{ .kernel = self.kernel_h, .stride = self.stride_h, .dilation = self.dilation_h, .before = self.pad_top, .after = self.pad_bottom, .ceil = self.ceil_mode },
            .{ .kernel = self.kernel_w, .stride = self.stride_w, .dilation = self.dilation_w, .before = self.pad_left, .after = self.pad_right, .ceil = self.ceil_mode },
        };
        var out = input;
        for (axes, out.axes[1..3]) |axis, *length| {
            length.* = try axis.count(dims, length.*);
            // A window of padding alone has no maximum.
            if (@max(axis.before, axis.after) >= axis.reach()) return error.InvalidPadding;
        }
        return out;
    }
};

/// The windows a convolution, a pool or an STFT slides along one axis.
pub const Axis = struct {
    kernel: usize,
    stride: usize = 1,
    dilation: usize = 1,
    before: usize = 0,
    after: usize = 0,
    /// Also count a last window that reaches past the padding.
    ceil: bool = false,

    /// The elements between a window's first tap and its last, both included.
    fn reach(self: Axis) usize {
        return (self.kernel - 1) *| self.dilation +| 1;
    }

    /// How many windows an axis of `input` elements has.
    pub fn count(self: Axis, dims: *dim_mod.Table, input: Dim) Error!Dim {
        if (input.size == 0) return error.EmptyDimension;
        if (self.kernel == 0) return error.InvalidKernel;
        if (self.stride == 0) return error.InvalidStride;
        if (self.dilation == 0) return error.InvalidDilation;

        const stride: Dim = .fixed(self.stride);
        // floor((padded - reach) / stride) + 1, or its ceil, as one division.
        const round = if (self.ceil) self.stride - 1 else 0;
        const padded = try dims.add(input, .fixed(self.before +| self.after +| self.stride +| round));
        if (padded.size < self.reach()) return error.EmptyOutput;
        var out = try dims.div(try dims.sub(padded, .fixed(self.reach())), stride);
        if (self.ceil) {
            // A window has to start before the padding at the end.
            const starts = try dims.div(try dims.add(input, .fixed(self.before +| self.stride - 1)), stride);
            out = try dims.min(out, starts);
        }
        if (out.size == 0) return error.EmptyOutput;
        return out;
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

test "windows along an axis: floor, ceil, dilation, padding, and invalid geometry" {
    var dims: dim_mod.Table = .{ .gpa = std.testing.allocator };
    defer dims.deinit();
    const cases = [_]struct { usize, Axis, Error!usize }{
        .{ 14, .{ .kernel = 3, .stride = 3 }, 4 },
        .{ 14, .{ .kernel = 3, .stride = 3, .ceil = true }, 5 },
        .{ 3, .{ .kernel = 2, .stride = 2, .after = 1, .ceil = true }, 2 },
        .{ 5, .{ .kernel = 2, .dilation = 2 }, 3 },
        .{ 5, .{ .kernel = 0 }, error.InvalidKernel },
        .{ 5, .{ .kernel = 2, .stride = 0 }, error.InvalidStride },
        .{ 1, .{ .kernel = 3 }, error.EmptyOutput },
    };
    for (cases) |case| {
        const got = case[1].count(&dims, .fixed(case[0]));
        try std.testing.expectEqual(case[2], if (got) |d| d.size else |err| err);
    }
    try std.testing.expectEqual(0, dims.exprs.items.len);
}

test "a window count's formula holds at every length" {
    var rng: std.Random.DefaultPrng = .init(3);
    const r = rng.random();
    for (0..400) |_| {
        const axis: Axis = .{
            .kernel = r.intRangeAtMost(usize, 1, 4),
            .stride = r.intRangeAtMost(usize, 1, 4),
            .dilation = r.intRangeAtMost(usize, 1, 3),
            .before = r.uintAtMost(usize, 3),
            .after = r.uintAtMost(usize, 3),
            .ceil = r.boolean(),
        };
        var dims: dim_mod.Table = .{ .gpa = std.testing.allocator };
        defer dims.deinit();
        const free = try axis.count(&dims, try dims.declare("T", 16));
        var values: [16]?u64 = undefined;
        for (1..32) |length| {
            const want = axis.count(&dims, .fixed(length)) catch continue;
            dim_mod.evaluate(dims.exprs.items, &.{length}, values[0..dims.exprs.items.len]);
            try std.testing.expectEqual(want.size, free.resolve(&values).?);
        }
    }
}

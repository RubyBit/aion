// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! How the operands of an elementwise op line up with its output, for both backends.
//!
//! Operands broadcast against the output, right-aligned, and every tensor is packed
//! row-major. `Walk` describes that with as few axes as the broadcast allows: output
//! axes of size 1 go, and neighbouring axes merge wherever every operand steps
//! through them alike. A same-shape op becomes one axis, a bias add two.

const std = @import("std");

pub const max_operands = 3;
pub const max_rank = 8;

pub const Walk = struct {
    /// At least 1. A one-element output is one axis of size 1.
    rank: u8,
    /// The merged output axes, INNERMOST FIRST: `dims[0]` is the axis whose
    /// elements are adjacent. Entries past `rank` are 0.
    dims: [max_rank]u32,
    /// Element strides of each operand along `dims`; 0 where it broadcasts. Along
    /// the innermost axis, `strides[k][0]`, every stride is 0 or 1.
    strides: [max_operands][max_rank]u32,

    /// The walk of `operands` (shapes) into `out_shape`. Each operand must have no
    /// more axes than the output; whether it broadcasts is the compiler's to check.
    /// The compiler builds a walk once per step, so an execution only reads it.
    /// Over `max_rank` axes or 2^32 - 1 elements is too large: both backends index
    /// an op's elements in 32 bits.
    pub fn of(out_shape: []const usize, operands: []const []const usize) error{TooLarge}!Walk {
        std.debug.assert(operands.len <= max_operands);
        for (operands) |shape| std.debug.assert(shape.len <= out_shape.len);
        if (out_shape.len > max_rank) return error.TooLarge;
        var w: Walk = .{ .rank = 0, .dims = @splat(0), .strides = @splat(@splat(0)) };
        // Every dim and stride is at most the element count.
        const n = count(out_shape);
        if (n > std.math.maxInt(u32)) return error.TooLarge;

        // An operand with all the output's elements has its layout; one with a
        // single element repeats it. Ops with only those need no merging.
        var flat = true;
        for (operands, 0..) |shape, k| {
            const m = count(shape);
            flat = flat and (m == n or m == 1);
            w.strides[k][0] = if (m == 1) 0 else 1;
        }
        if (flat) {
            w.rank = 1;
            w.dims[0] = @intCast(n);
            return w;
        }
        w.strides = @splat(@splat(0));

        // Each operand's packed stride at the current axis.
        var packed_stride: [max_operands]usize = @splat(1);

        // Innermost first, merging an axis into the one inside it when every operand
        // continues contiguously (or keeps broadcasting) across the boundary.
        var axis = out_shape.len;
        while (axis > 0) {
            axis -= 1;
            const dim = out_shape[axis];
            if (dim == 1) continue;
            var stride: [max_operands]usize = undefined;
            var merge = w.rank > 0;
            for (operands, 0..) |shape, k| {
                const off = out_shape.len - shape.len;
                const own = axis >= off and shape[axis - off] != 1;
                stride[k] = if (own) packed_stride[k] else 0;
                if (own) packed_stride[k] *= dim;
                if (merge and stride[k] != @as(usize, w.strides[k][w.rank - 1]) * w.dims[w.rank - 1]) merge = false;
            }
            if (merge) {
                w.dims[w.rank - 1] *= @intCast(dim);
                continue;
            }
            w.dims[w.rank] = @intCast(dim);
            for (0..operands.len) |k| w.strides[k][w.rank] = @intCast(stride[k]);
            w.rank += 1;
        }
        std.debug.assert(w.rank > 0); // a one-element output is flat
        return w;
    }

    fn count(shape: []const usize) usize {
        var n: usize = 1;
        for (shape) |d| n *= d;
        return n;
    }

    pub fn elems(self: *const Walk) usize {
        var n: usize = 1;
        for (self.dims[0..self.rank]) |d| n *= d;
        return n;
    }

    /// How operand `k`'s element for output element `i` is found.
    pub fn read(self: *const Walk, k: usize) Read {
        const s = self.strides[k][0..self.rank];
        // The operand's own packed axes from the inside, then only broadcast axes.
        var own: usize = 0;
        var acc: u32 = 1;
        while (own < self.rank and s[own] == acc) : (own += 1) acc *= self.dims[own];
        if (own == 0) {
            for (s) |st| if (st != 0) return .strided;
            return .scalar;
        }
        for (s[own..]) |st| if (st != 0) return .strided;
        return if (own == self.rank) .same else .{ .suffix = acc };
    }
};

pub const Read = union(enum) {
    /// Element `i`.
    same,
    /// Element 0.
    scalar,
    /// Element `i % len`: the operand repeats over leading axes (a bias add).
    suffix: u32,
    /// Through the walk's dims and the operand's strides.
    strided,
};

test "broadcast walk: same-shape merges to one axis" {
    const w = try Walk.of(&.{ 2, 3, 4 }, &.{ &.{ 2, 3, 4 }, &.{ 2, 3, 4 } });
    try std.testing.expectEqual(1, w.rank);
    try std.testing.expectEqual(24, w.dims[0]);
    try std.testing.expectEqual(Read.same, w.read(0));
    try std.testing.expectEqual(Read.same, w.read(1));
}

test "broadcast walk: a bias is a suffix, a scalar is a scalar" {
    const w = try Walk.of(&.{ 2, 3, 4 }, &.{ &.{ 2, 3, 4 }, &.{4}, &.{ 1, 1 } });
    try std.testing.expectEqual(2, w.rank);
    try std.testing.expectEqualSlices(u32, &.{ 4, 6 }, w.dims[0..2]);
    try std.testing.expectEqual(Read.same, w.read(0));
    try std.testing.expectEqual(Read{ .suffix = 4 }, w.read(1));
    try std.testing.expectEqual(Read.scalar, w.read(2));
}

test "broadcast walk: a column broadcast is strided and keeps 0/1 inner strides" {
    const w = try Walk.of(&.{ 5, 1, 3 }, &.{ &.{ 5, 1, 1 }, &.{ 1, 1, 3 } });
    try std.testing.expectEqual(2, w.rank);
    try std.testing.expectEqualSlices(u32, &.{ 3, 5 }, w.dims[0..2]);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, w.strides[0][0..2]);
    try std.testing.expectEqualSlices(u32, &.{ 1, 0 }, w.strides[1][0..2]);
    try std.testing.expectEqual(Read.strided, w.read(0));
    try std.testing.expectEqual(Read{ .suffix = 3 }, w.read(1));
}

test "broadcast walk: one element" {
    const w = try Walk.of(&.{ 1, 1 }, &.{ &.{1}, &.{ 1, 1 } });
    try std.testing.expectEqual(1, w.rank);
    try std.testing.expectEqual(1, w.elems());
    try std.testing.expectEqual(Read.scalar, w.read(0));
}

test "broadcast walk: over 2^32 - 1 elements is too large" {
    try std.testing.expectError(error.TooLarge, Walk.of(&.{ 1 << 16, 1 << 16 }, &.{&.{ 1 << 16, 1 << 16 }}));
}

// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! Every reduction, once: how two partial results combine, and the vectorized fold
//! over a run of elements.
//!
//! Floats accumulate in f32 (f16 widened); i32 in i32, where a sum wraps as it does
//! on the GPU. `mean` folds as a sum and divides at the end (`finish`).

const std = @import("std");
const types = @import("../../types.zig");
const simd = @import("simd.zig");

const ReduceOp = types.ReduceOp;

const lanes = simd.lanesF32();

/// What a run of `T` accumulates in.
pub fn Acc(comptime T: type) type {
    return if (T == i32) i32 else f32;
}

/// The result of reducing nothing, which every partial starts from.
pub fn identity(comptime op: ReduceOp, comptime A: type) A {
    const float = A == f32;
    return switch (op) {
        .sum, .mean => 0,
        .max => if (float) -std.math.inf(A) else std.math.minInt(A),
        .min => if (float) std.math.inf(A) else std.math.maxInt(A),
    };
}

/// Two partial results as one; elementwise over vectors.
pub inline fn combine(comptime op: ReduceOp, a: anytype, b: @TypeOf(a)) @TypeOf(a) {
    return switch (op) {
        .sum, .mean => if (comptime isInt(@TypeOf(a))) a +% b else a + b,
        .max => @max(a, b),
        .min => @min(a, b),
    };
}

/// `src[0..n]` folded into `acc`.
pub fn fold(comptime op: ReduceOp, comptime T: type, acc: Acc(T), src: [*]align(1) const T, n: usize) Acc(T) {
    const A = Acc(T);
    const V = @Vector(lanes, A);
    var v: V = @splat(identity(op, A));
    const whole = n - n % lanes;
    var i: usize = 0;
    while (i < whole) : (i += lanes) {
        const raw = simd.load(@Vector(lanes, T), src + i);
        v = combine(op, v, if (T == f16) @as(V, @floatCast(raw)) else raw);
    }
    var r = combine(op, acc, @reduce(comptime across(op), v));
    while (i < n) : (i += 1) r = combine(op, r, widen(T, src[i]));
    return r;
}

/// `combine` across a vector's lanes. An integer `.Add` wraps, as `combine` does.
fn across(comptime op: ReduceOp) std.builtin.ReduceOp {
    return switch (op) {
        .sum, .mean => .Add,
        .max => .Max,
        .min => .Min,
    };
}

/// A finished accumulator `acc` over `count` elements, stored as `T`.
pub fn finish(comptime op: ReduceOp, comptime T: type, acc: Acc(T), count: usize) T {
    const r = if (op == .mean) acc / @as(f32, @floatFromInt(count)) else acc;
    return if (T == f16) @floatCast(r) else r;
}

pub inline fn widen(comptime T: type, x: T) Acc(T) {
    return if (T == f16) @floatCast(x) else x;
}

fn isInt(comptime V: type) bool {
    return switch (@typeInfo(V)) {
        .int => true,
        .vector => |v| @typeInfo(v.child) == .int,
        else => false,
    };
}

test "reduce: every op folds a run with a partial tail" {
    const x = [_]f32{ 3, -1, 4, 1, -5, 9, 2, -6, 5, 3, 5 };
    inline for (.{ .{ ReduceOp.sum, 20 }, .{ ReduceOp.max, 9 }, .{ ReduceOp.min, -6 } }) |c| {
        const r = fold(c[0], f32, identity(c[0], f32), &x, x.len);
        try std.testing.expectEqual(@as(f32, c[1]), finish(c[0], f32, r, x.len));
    }
    const m = fold(.mean, f32, 0, &x, x.len);
    try std.testing.expectApproxEqAbs(@as(f32, 20.0 / 11.0), finish(.mean, f32, m, x.len), 1e-6);
}

test "reduce: an i32 sum wraps; max and min are exact" {
    const x = [_]i32{ std.math.maxInt(i32), 1, -7, 3, 2, 8, -9, 4, 0 };
    try std.testing.expectEqual(std.math.minInt(i32) + 1, fold(.sum, i32, 0, &x, x.len));
    try std.testing.expectEqual(std.math.maxInt(i32), fold(.max, i32, identity(.max, i32), &x, x.len));
    try std.testing.expectEqual(-9, fold(.min, i32, identity(.min, i32), &x, x.len));
}

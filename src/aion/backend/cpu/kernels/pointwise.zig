// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! Every elementwise op, once: its math over a vector, and the loop that runs it
//! along one row of the output.
//!
//! f16 operands are widened to f32 for the math and rounded once on store, so an
//! f16 op rounds exactly where the GPU's does. A float stored as i32 loses
//! its fraction and clamps to i32's range, as the GPU's conversion does. The
//! activations use the fast approximations in `fast_math.zig`, which the GPU kernels replicate bit for bit.

const std = @import("std");
const types = @import("../../types.zig");
const executable = @import("../../../runtime/executable.zig");
const simd = @import("simd.zig");
const fast = @import("fast_math.zig");

const MapOp = executable.MapOp;
const UnaryOp = types.UnaryOp;
const BinaryOp = types.ElemwiseBinaryOp;

pub const lanes = simd.lanesF32();
const F = @Vector(lanes, f32);
const I = @Vector(lanes, i32);

/// The type an element of storage type `T` is computed in.
fn Math(comptime T: type) type {
    return if (T == i32) i32 else f32;
}

pub fn unary(comptime op: UnaryOp, x: F) F {
    return switch (op) {
        .relu => @max(x, @as(F, @splat(0))),
        .gelu => blk: {
            const t = @as(F, @splat(0.7978845608028654)) * (x + @as(F, @splat(0.044715)) * (x * x * x));
            break :blk @as(F, @splat(0.5)) * x * (@as(F, @splat(1)) + fast.tanhApproxVecF32(lanes, t));
        },
        .silu => x * fast.sigmoidApproxVecF32(lanes, x),
        .sigmoid => fast.sigmoidApproxVecF32(lanes, x),
        .tanh => fast.tanhApproxVecF32(lanes, x),
        .sqrt => @sqrt(x),
        .log => @log(x),
        .exp => @exp(x),
        .abs => @abs(x),
        .sin => @sin(x),
        .cos => @cos(x),
        .round => blk: {
            // `@round` takes halves away from zero. Adding 2^23 leaves a float no
            // fraction bits, so the addition itself rounds, halves to even; past it
            // every float is whole already.
            const whole: F = @splat(8388608.0);
            const r = (@abs(x) + whole) - whole;
            break :blk @select(f32, @abs(x) < whole, @select(f32, x < @as(F, @splat(0)), -r, r), x);
        },
        .floor => @floor(x),
    };
}

/// `op(a, b)` over f32 or i32 vectors. A comparison returns i32 1 or 0.
pub fn binary(comptime op: BinaryOp, a: anytype, b: @TypeOf(a)) if (op.isComparison()) I else @TypeOf(a) {
    const V = @TypeOf(a);
    const one: I = @splat(1);
    const zero: I = @splat(0);
    return switch (op) {
        .add => a + b,
        .sub => a - b,
        .mul => a * b,
        .div => if (V == I)
            // Truncating, and zero where the divisor is.
            @select(i32, b == zero, zero, @divTrunc(a, @select(i32, b == zero, one, b)))
        else
            a / b,
        .max => @max(a, b),
        .min => @min(a, b),
        .eq => @select(i32, a == b, one, zero),
        .ne => @select(i32, a != b, one, zero),
        .lt => @select(i32, a < b, one, zero),
        .gt => @select(i32, a > b, one, zero),
        .le => @select(i32, a <= b, one, zero),
        .ge => @select(i32, a >= b, one, zero),
    };
}

/// One operand of a row: `step` is 1 to walk it, 0 to repeat its first element.
pub fn Operand(comptime T: type) type {
    return struct { ptr: [*]align(1) const T, step: usize };
}

/// `out[i] = op(x0[i], x1[i], x2[i])` for `i < len`, each operand walked or repeated.
/// `T` is the operands' storage type (`where` reads its i32 condition as operand 0),
/// `O` the output's.
///
/// A row of walked operands is one pass. With a repeated operand it runs in blocks:
/// the operand is written out once, a block long, so inside a block every operand
/// is a plain array and the loop has no branches.
pub fn row(
    comptime op: MapOp,
    comptime T: type,
    comptime O: type,
    out: [*]align(1) O,
    ops: [3]Operand(T),
    cond: Operand(i32),
    len: usize,
) void {
    const count = comptime operandCount(op);
    // Every operand walked: one pass, no blocks.
    var walked = op != .where or cond.step != 0;
    inline for (0..count) |k| walked = walked and ops[k].step != 0;
    if (walked) {
        var src: [count][*]align(1) const T = undefined;
        inline for (0..count) |k| src[k] = ops[k].ptr;
        return contiguous(op, T, O, out, src, cond.ptr, len);
    }

    var rep: [count][block]T = undefined;
    var src: [count][*]align(1) const T = undefined;
    var adv: [count]usize = undefined;
    inline for (0..count) |k| {
        if (ops[k].step == 0) {
            @memset(rep[k][0..@min(len, block)], ops[k].ptr[0]);
            src[k] = &rep[k];
            adv[k] = 0;
        } else {
            src[k] = ops[k].ptr;
            adv[k] = block;
        }
    }
    var rep_c: [block]i32 = undefined;
    var src_c: [*]align(1) const i32 = cond.ptr;
    var adv_c: usize = block;
    if (op == .where and cond.step == 0) {
        @memset(rep_c[0..@min(len, block)], cond.ptr[0]);
        src_c = &rep_c;
        adv_c = 0;
    }

    var i: usize = 0;
    while (i < len) : (i += block) {
        contiguous(op, T, O, out + i, src, src_c, @min(block, len - i));
        inline for (0..count) |k| src[k] += adv[k];
        if (op == .where) src_c += adv_c;
    }
}

/// Elements per block of a row; a multiple of every vector width.
const block = 256;

/// `out[i] = op(src[0][i], ...)` for `i < n`, every operand read in step with the
/// output (a `where` reads its condition from `cond`).
pub fn contiguous(
    comptime op: MapOp,
    comptime T: type,
    comptime O: type,
    out: [*]align(1) O,
    src: [operandCount(op)][*]align(1) const T,
    cond: [*]align(1) const i32,
    n: usize,
) void {
    const count = comptime operandCount(op);
    const V = @Vector(lanes, Math(T));
    var xs: [3]V = undefined;
    var j: usize = 0;
    while (j + lanes <= n) : (j += lanes) {
        inline for (0..count) |k| xs[k] = loadVec(T, src[k] + j);
        const c: I = if (op == .where) simd.load(I, cond + j) else undefined;
        storeVec(O, out + j, apply(op, V, xs, c));
    }
    if (j == n) return;
    // The tail, through a zero-padded vector.
    const tail = n - j;
    inline for (0..count) |k| {
        var buf: [lanes]T = @splat(0);
        for (0..tail) |t| buf[t] = src[k][j + t];
        xs[k] = loadVec(T, &buf);
    }
    var cbuf: [lanes]i32 = @splat(0);
    if (op == .where) for (0..tail) |t| {
        cbuf[t] = cond[j + t];
    };
    const y: [lanes]O = narrow(O, apply(op, V, xs, @as(I, cbuf)));
    for (0..tail) |t| out[j + t] = y[t];
}

/// Operands `row` reads through `ops`: a `where` reads its condition separately.
pub fn operandCount(comptime op: MapOp) usize {
    return if (op == .where) 2 else op.arity();
}

inline fn apply(comptime op: MapOp, comptime V: type, xs: [3]V, cond: I) Result(op, V) {
    return switch (op) {
        .unary => |u| unary(u, xs[0]),
        .binary => |b| binary(b, xs[0], xs[1]),
        .gate => |act| unary(act, xs[0]) * xs[1],
        .where => @select(@typeInfo(V).vector.child, cond != @as(I, @splat(0)), xs[0], xs[1]),
        .cast => xs[0],
    };
}

fn Result(comptime op: MapOp, comptime V: type) type {
    return switch (op) {
        .binary => |b| if (b.isComparison()) I else V,
        else => V,
    };
}

/// A vector of `T` from `p`, widened to its math type.
inline fn loadVec(comptime T: type, p: [*]align(1) const T) @Vector(lanes, Math(T)) {
    const raw = simd.load(@Vector(lanes, T), p);
    return if (T == f16) @floatCast(raw) else raw;
}

inline fn storeVec(comptime O: type, out: [*]align(1) O, y: anytype) void {
    simd.store(@Vector(lanes, O), out, narrow(O, y));
}

/// `y`, an f32 or i32 vector, as `O`.
inline fn narrow(comptime O: type, y: anytype) @Vector(lanes, O) {
    const from_int = @typeInfo(@TypeOf(y)).vector.child == i32;
    if (O == i32) {
        if (from_int) return y;
        // The bounds are the f32s nearest i32's range inside it.
        const r = std.math.clamp(y, @as(F, @splat(-2147483648.0)), @as(F, @splat(2147483520.0)));
        return @intFromFloat(r);
    }
    if (from_int) return @floatFromInt(y);
    return if (O == f16) @floatCast(y) else y;
}

inline fn widen(comptime T: type, x: T) Math(T) {
    return if (T == f16) @floatCast(x) else x;
}

test "pointwise: i32 division truncates and is zero by zero" {
    const a: I = @splat(-7);
    var b: I = @splat(2);
    b[1] = 0;
    const q = binary(.div, a, b);
    try std.testing.expectEqual(-3, q[0]);
    try std.testing.expectEqual(0, q[1]);
}

test "pointwise: a row repeats a stepped-out operand and handles a partial tail" {
    const a = [_]f32{ 1, 2, 3, 4, 5, 6, 7 };
    const b = [_]f32{10};
    var out: [7]f32 = undefined;
    const ops: [3]Operand(f32) = .{ .{ .ptr = &a, .step = 1 }, .{ .ptr = &b, .step = 0 }, undefined };
    row(.{ .binary = .add }, f32, f32, &out, ops, undefined, out.len);
    try std.testing.expectEqualSlices(f32, &.{ 11, 12, 13, 14, 15, 16, 17 }, &out);
}

test "pointwise: a cast to i32 truncates and clamps" {
    const x = [_]f32{ 2.5, -2.5, 1.49, -0.5, 3e9, -3e9, 7.0 };
    var out: [x.len]i32 = undefined;
    const ops: [3]Operand(f32) = .{ .{ .ptr = &x, .step = 1 }, undefined, undefined };
    row(.cast, f32, i32, &out, ops, undefined, out.len);
    try std.testing.expectEqualSlices(i32, &.{ 2, -2, 1, 0, 2147483520, -2147483648, 7 }, &out);
}

test "pointwise: round takes halves to even" {
    const x = [_]f32{ 0.5, 1.5, 2.5, -0.5, -1.5, 2.51, 8388609.0, -3e9, 0.49999997 };
    var out: [x.len]f32 = undefined;
    const ops: [3]Operand(f32) = .{ .{ .ptr = &x, .step = 1 }, undefined, undefined };
    row(.{ .unary = .round }, f32, f32, &out, ops, undefined, out.len);
    try std.testing.expectEqualSlices(f32, &.{ 0, 2, 2, 0, -2, 3, 8388609.0, -3e9, 0 }, &out);
}

test "pointwise: where picks by an i32 condition" {
    const c = [_]i32{ 1, 0, 2, 0, 0 };
    const a = [_]f16{ 1, 1, 1, 1, 1 };
    const b = [_]f16{-1};
    var out: [5]f16 = undefined;
    const ops: [3]Operand(f16) = .{ .{ .ptr = &a, .step = 1 }, .{ .ptr = &b, .step = 0 }, undefined };
    row(.where, f16, f16, &out, ops, .{ .ptr = &c, .step = 1 }, out.len);
    try std.testing.expectEqualSlices(f16, &.{ 1, -1, 1, -1, -1 }, &out);
}

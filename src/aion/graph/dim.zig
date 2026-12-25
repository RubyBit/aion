// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! The length of a tensor axis, which a model may leave open until it runs.
//!
//! An input declares an axis free by naming it (`Table.declare`). Every length an op
//! derives from it is a formula over that name: a convolution of `T` with a stride of
//! 2 is `(T + 1) // 2` long. A `Dim` holds that formula next to the size it has in the
//! graph being authored, and `Table`'s arithmetic computes both, so a shape rule says
//! once how long its output is.
//!
//! Running a model needs none of this: `evaluate` turns the formulas into sizes for
//! one run's inputs, and the graph built from those has only fixed lengths.
const std = @import("std");

/// The most axes a tensor can have, here and in the storage and execution layers.
pub const max_rank: usize = 8;

pub const Error = error{
    OutOfMemory,
    /// A length below zero or too large, or a name declared at two sizes.
    InvalidLength,
};

pub const Dim = struct {
    /// The length, or for a free one the length it was authored at. A package does not
    /// store the latter, so a free length read from a file has 0 here.
    size: usize,
    /// The `Table` entry a free length follows; null for a fixed length.
    formula: ?u32 = null,

    pub fn fixed(size: usize) Dim {
        return .{ .size = size };
    }

    /// This length given every formula's value, or null if it has none.
    pub fn resolve(self: Dim, values: []const ?u64) ?usize {
        const formula = self.formula orelse return self.size;
        return std.math.cast(usize, values[formula] orelse return null);
    }
};

/// The lengths of one tensor's axes, held by value.
pub const Shape = struct {
    axes: [max_rank]Dim = undefined,
    rank: usize = 0,

    pub fn slice(self: *const Shape) []const Dim {
        return self.axes[0..self.rank];
    }

    pub fn append(self: *Shape, dim: Dim) error{RankMismatch}!void {
        return self.insert(self.rank, dim);
    }

    pub fn insert(self: *Shape, axis: usize, dim: Dim) error{RankMismatch}!void {
        if (self.rank == max_rank) return error.RankMismatch;
        self.rank += 1;
        @memmove(self.axes[axis + 1 .. self.rank], self.axes[axis .. self.rank - 1]);
        self.axes[axis] = dim;
    }

    /// Without `axis`. A tensor has at least one axis, so the last one left becomes 1.
    pub fn remove(self: *Shape, axis: usize) void {
        if (self.rank == 1) {
            self.axes[0] = .fixed(1);
            return;
        }
        @memmove(self.axes[axis .. self.rank - 1], self.axes[axis + 1 .. self.rank]);
        self.rank -= 1;
    }
};

pub const Binary = struct { lhs: Dim, rhs: Dim };

/// A formula. Its operands are lengths, whose own formulas come earlier in the table.
pub const Expr = union(enum) {
    /// The free length declared under this index.
    symbol: u32,
    add: Binary,
    sub: Binary,
    mul: Binary,
    floor_div: Binary,
    max: Binary,

    fn value(self: Expr, symbols: []const ?u64, earlier: []const ?u64) ?u64 {
        const operands: Binary = switch (self) {
            .symbol => |index| return symbols[index],
            inline else => |b| b,
        };
        const a: u64 = operands.lhs.resolve(earlier) orelse return null;
        const b: u64 = operands.rhs.resolve(earlier) orelse return null;
        return switch (self) {
            .symbol => unreachable,
            .add => std.math.add(u64, a, b) catch null,
            .sub => std.math.sub(u64, a, b) catch null,
            .mul => std.math.mul(u64, a, b) catch null,
            .floor_div => std.math.divFloor(u64, a, b) catch null,
            .max => @max(a, b),
        };
    }

    /// Whether this is entry `index` of a table that declares `symbols` names, reading
    /// only entries before it.
    pub fn valid(self: Expr, index: usize, symbols: usize) bool {
        switch (self) {
            .symbol => |s| return s < symbols,
            inline else => |b| {
                for ([_]Dim{ b.lhs, b.rhs }) |d| if (d.formula) |f| if (f >= index) return false;
                return true;
            },
        }
    }
};

/// Every formula's value for these symbol lengths: null where one is not given, or
/// where the arithmetic leaves the lengths there are.
pub fn evaluate(exprs: []const Expr, symbols: []const ?u64, values: []?u64) void {
    for (exprs, values, 0..) |expr, *out, i| out.* = expr.value(symbols, values[0..i]);
}

/// A graph's free lengths and the formulas over them.
///
/// Equal formulas share an entry, and each is simplified as it is made: a convolution
/// that keeps the length of `T` gives `T`. A formula left unsimplified is only longer
/// to read, never wrong.
pub const Table = struct {
    gpa: std.mem.Allocator,
    symbols: std.ArrayList(Symbol) = .empty,
    exprs: std.ArrayList(Expr) = .empty,

    pub const Symbol = struct { name: []const u8, dim: Dim };

    pub const Op = enum { add, sub, mul, floor_div, max };

    pub fn deinit(self: *Table) void {
        for (self.symbols.items) |s| self.gpa.free(s.name);
        self.symbols.deinit(self.gpa);
        self.exprs.deinit(self.gpa);
        self.* = undefined;
    }

    /// The free length `name`, authored at `size`. Declaring a name again gives the
    /// same length, so the axes it names always have one size.
    pub fn declare(self: *Table, name: []const u8, size: usize) Error!Dim {
        if (self.symbol(name)) |dim| return if (dim.size == size) dim else error.InvalidLength;
        try self.symbols.ensureUnusedCapacity(self.gpa, 1);
        const owned = try self.gpa.dupe(u8, name);
        errdefer self.gpa.free(owned);
        const dim = try self.intern(.{ .symbol = @intCast(self.symbols.items.len) }, size);
        self.symbols.appendAssumeCapacity(.{ .name = owned, .dim = dim });
        return dim;
    }

    pub fn symbol(self: *const Table, name: []const u8) ?Dim {
        for (self.symbols.items) |s| if (std.mem.eql(u8, s.name, name)) return s.dim;
        return null;
    }

    pub fn apply(self: *Table, op: Op, a: Dim, b: Dim) Error!Dim {
        return switch (op) {
            .add => self.add(a, b),
            .sub => self.sub(a, b),
            .mul => self.mul(a, b),
            .floor_div => self.div(a, b),
            .max => self.max(a, b),
        };
    }

    pub fn add(self: *Table, a: Dim, b: Dim) Error!Dim {
        const size = std.math.add(usize, a.size, b.size) catch return error.InvalidLength;
        if (a.formula == null) return self.shifted(b, a.size, size);
        if (b.formula == null) return self.shifted(a, b.size, size);
        // (x - b) + b, as the two halves of a split concatenate.
        if (self.operands(.sub, a)) |e| if (same(e.rhs, b)) return e.lhs;
        if (self.operands(.sub, b)) |e| if (same(e.rhs, a)) return e.lhs;
        return self.intern(.{ .add = ordered(a, b) }, size);
    }

    pub fn sub(self: *Table, a: Dim, b: Dim) Error!Dim {
        const size = std.math.sub(usize, a.size, b.size) catch return error.InvalidLength;
        if (b.formula == null) return self.shifted(a, -@as(i128, b.size), size);
        if (same(a, b)) return .fixed(0);
        if (self.operands(.add, a)) |e| {
            if (same(e.lhs, b)) return e.rhs;
            if (same(e.rhs, b)) return e.lhs;
        }
        return self.intern(.{ .sub = .{ .lhs = a, .rhs = b } }, size);
    }

    pub fn mul(self: *Table, a: Dim, b: Dim) Error!Dim {
        const size = std.math.mul(usize, a.size, b.size) catch return error.InvalidLength;
        if (a.formula == null) return self.scaled(b, a.size, size);
        if (b.formula == null) return self.scaled(a, b.size, size);
        return self.intern(.{ .mul = ordered(a, b) }, size);
    }

    /// Rounds down.
    pub fn div(self: *Table, a: Dim, b: Dim) Error!Dim {
        const size = std.math.divFloor(usize, a.size, b.size) catch return error.InvalidLength;
        if (a.formula == null and b.formula == null) return .fixed(size);
        if (same(a, b)) return .fixed(1);
        if (b.formula == null) {
            if (b.size == 1) return a;
            // (x * c) // b and (x // c) // b, for fixed c.
            if (self.operands(.mul, a)) |e| if (e.rhs.formula == null and e.rhs.size % b.size == 0) {
                return self.scaled(e.lhs, e.rhs.size / b.size, size);
            };
            if (self.operands(.floor_div, a)) |e| if (e.rhs.formula == null) {
                const by = std.math.mul(usize, e.rhs.size, b.size) catch return error.InvalidLength;
                return self.intern(.{ .floor_div = .{ .lhs = e.lhs, .rhs = .fixed(by) } }, size);
            };
        } else if (self.operands(.mul, a)) |e| {
            if (same(e.lhs, b)) return e.rhs;
            if (same(e.rhs, b)) return e.lhs;
        }
        return self.intern(.{ .floor_div = .{ .lhs = a, .rhs = b } }, size);
    }

    pub fn max(self: *Table, a: Dim, b: Dim) Error!Dim {
        const size = @max(a.size, b.size);
        if (a.formula == null and b.formula == null) return .fixed(size);
        if (same(a, b)) return a;
        return self.intern(.{ .max = ordered(a, b) }, size);
    }

    /// `min(a, b)`, as the sum less the larger: the formulas have no minimum.
    pub fn min(self: *Table, a: Dim, b: Dim) Error!Dim {
        return self.sub(try self.add(a, b), try self.max(a, b));
    }

    /// `x + by`, joined with a fixed amount `x` already adds or takes.
    fn shifted(self: *Table, x: Dim, by: i128, size: usize) Error!Dim {
        if (x.formula == null) return .fixed(size);
        var base = x;
        var total = by;
        if (self.operands(.add, x)) |e| if (e.rhs.formula == null) {
            base = e.lhs;
            total += e.rhs.size;
        };
        if (self.operands(.sub, x)) |e| if (e.rhs.formula == null) {
            base = e.lhs;
            total -= e.rhs.size;
        };
        if (total == 0) return base;
        const amount: Dim = .fixed(std.math.cast(usize, @abs(total)) orelse return error.InvalidLength);
        const terms: Binary = .{ .lhs = base, .rhs = amount };
        return self.intern(if (total > 0) .{ .add = terms } else .{ .sub = terms }, size);
    }

    /// `x * by`, joined with a fixed factor `x` already has.
    fn scaled(self: *Table, x: Dim, by: usize, size: usize) Error!Dim {
        if (x.formula == null or by == 0) return .fixed(size);
        if (by == 1) return x;
        if (self.operands(.mul, x)) |e| if (e.rhs.formula == null) {
            const factor = std.math.mul(usize, e.rhs.size, by) catch return error.InvalidLength;
            return self.intern(.{ .mul = .{ .lhs = e.lhs, .rhs = .fixed(factor) } }, size);
        };
        return self.intern(.{ .mul = .{ .lhs = x, .rhs = .fixed(by) } }, size);
    }

    /// The operands of `x`, if its formula is an `op`.
    fn operands(self: *const Table, comptime op: Op, x: Dim) ?Binary {
        const expr = self.exprs.items[x.formula orelse return null];
        return if (expr == @field(std.meta.Tag(Expr), @tagName(op))) @field(expr, @tagName(op)) else null;
    }

    fn intern(self: *Table, expr: Expr, size: usize) Error!Dim {
        const index = for (self.exprs.items, 0..) |known, i| {
            if (std.meta.eql(known, expr)) break i;
        } else self.exprs.items.len;
        if (index == self.exprs.items.len) try self.exprs.append(self.gpa, expr);
        return .{ .size = size, .formula = @intCast(index) };
    }

    /// Whether `a` and `b` are one length at every size.
    pub fn same(a: Dim, b: Dim) bool {
        return a.formula == b.formula and (a.formula != null or a.size == b.size);
    }

    /// The operands of an op whose order does not matter, oldest first.
    fn ordered(a: Dim, b: Dim) Binary {
        const swap = if (a.formula) |x| if (b.formula) |y| y < x else false else true;
        return if (swap) .{ .lhs = b, .rhs = a } else .{ .lhs = a, .rhs = b };
    }
};

/// Writes `dim`, a length over the formulas `exprs`, as Python would compute it:
/// `(T + 1) // 2`. `symbols` are the declared lengths, anything with a `name`.
pub fn write(dim: Dim, exprs: []const Expr, symbols: anytype, w: *std.Io.Writer) std.Io.Writer.Error!void {
    return writeIn(dim, exprs, symbols, w, 0);
}

/// Writes `dim` as an operand of something that binds as tightly as `outer`.
fn writeIn(dim: Dim, exprs: []const Expr, symbols: anytype, w: *std.Io.Writer, outer: u8) std.Io.Writer.Error!void {
    const formula = dim.formula orelse return w.print("{d}", .{dim.size});
    const sign: []const u8, const binds: u8, const terms: Binary = switch (exprs[formula]) {
        .symbol => |index| return w.writeAll(symbols[index].name),
        .max => |b| {
            try w.writeAll("max(");
            try writeIn(b.lhs, exprs, symbols, w, 0);
            try w.writeAll(", ");
            try writeIn(b.rhs, exprs, symbols, w, 0);
            return w.writeAll(")");
        },
        .add => |b| .{ " + ", 1, b },
        .sub => |b| .{ " - ", 1, b },
        .mul => |b| .{ " * ", 2, b },
        .floor_div => |b| .{ " // ", 2, b },
    };
    if (binds < outer) try w.writeAll("(");
    try writeIn(terms.lhs, exprs, symbols, w, binds);
    try w.writeAll(sign);
    try writeIn(terms.rhs, exprs, symbols, w, binds + 1);
    if (binds < outer) try w.writeAll(")");
}

const testing = std.testing;

fn expectText(t: *const Table, want: []const u8, got: Dim) !void {
    var buf: [128]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try write(got, t.exprs.items, t.symbols.items, &w);
    try testing.expectEqualStrings(want, w.buffered());
}

test "formulas simplify, and read as they were meant" {
    var t: Table = .{ .gpa = testing.allocator };
    defer t.deinit();
    const T = try t.declare("T", 12);
    const H = try t.declare("H", 5);
    const n = Dim.fixed;

    try testing.expectEqual(T, try t.declare("T", 12));
    try testing.expectError(error.InvalidLength, t.declare("T", 13));

    const cases = [_]struct { []const u8, Dim }{
        .{ "T", try t.sub(try t.add(T, n(2)), n(2)) },
        .{ "T", try t.add(try t.sub(T, n(3)), n(3)) },
        .{ "T - 1", try t.sub(try t.add(n(2), T), n(3)) },
        .{ "T", try t.add(H, try t.sub(T, H)) },
        .{ "T", try t.sub(try t.add(T, H), H) },
        .{ "0", try t.sub(T, T) },
        .{ "T * 6", try t.mul(n(2), try t.mul(T, n(3))) },
        .{ "T * 2", try t.div(try t.mul(T, n(6)), n(3)) },
        .{ "T // 6", try t.div(try t.div(T, n(2)), n(3)) },
        .{ "H", try t.div(try t.mul(H, T), T) },
        .{ "T * H", try t.mul(H, T) },
        .{ "max(T, H)", try t.max(H, T) },
        .{ "T", try t.min(T, T) },
        .{ "(T + 1) // 2", try t.div(try t.add(T, n(1)), n(2)) },
        .{ "(T + 3) // 4 * 4", try t.mul(try t.div(try t.add(T, n(3)), n(4)), n(4)) },
        .{ "T * (H // 2)", try t.mul(T, try t.div(H, n(2))) },
        .{ "7", try t.add(n(3), n(4)) },
    };
    for (cases) |case| try expectText(&t, case[0], case[1]);

    try testing.expectError(error.InvalidLength, t.sub(H, T));
    try testing.expectError(error.InvalidLength, t.div(T, n(0)));
}

test "a formula's value at the authored lengths is its size" {
    var t: Table = .{ .gpa = testing.allocator };
    defer t.deinit();
    var rng: std.Random.DefaultPrng = .init(7);
    const r = rng.random();

    var made: [400]Dim = undefined;
    made[0] = try t.declare("A", 9);
    made[1] = try t.declare("B", 4);
    var len: usize = 2;
    while (len < made.len) {
        const a = made[r.uintLessThan(usize, len)];
        const b = if (r.boolean()) made[r.uintLessThan(usize, len)] else Dim.fixed(r.uintLessThan(usize, 6));
        // Sizes stay small enough to keep multiplying.
        if (a.size > 1 << 20 or b.size > 1 << 20) continue;
        made[len] = t.apply(r.enumValue(Table.Op), a, b) catch |err| switch (err) {
            error.InvalidLength => continue,
            else => return err,
        };
        len += 1;
    }

    for (t.exprs.items, 0..) |expr, i| try testing.expect(expr.valid(i, 2));
    const values = try testing.allocator.alloc(?u64, t.exprs.items.len);
    defer testing.allocator.free(values);
    evaluate(t.exprs.items, &.{ 9, 4 }, values);
    for (made) |dim| try testing.expectEqual(dim.size, dim.resolve(values).?);
}

test "a formula has no value without its symbols, or below zero" {
    var t: Table = .{ .gpa = testing.allocator };
    defer t.deinit();
    const last = try t.sub(try t.declare("T", 8), .fixed(3));
    var values: [2]?u64 = undefined;
    evaluate(t.exprs.items, &.{3}, &values);
    try testing.expectEqual(0, last.resolve(&values).?);
    evaluate(t.exprs.items, &.{2}, &values);
    try testing.expectEqual(null, last.resolve(&values));
    evaluate(t.exprs.items, &.{null}, &values);
    try testing.expectEqual(null, last.resolve(&values));
}

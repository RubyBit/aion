// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! Elementwise ops and casts (`Map` steps), and same-shape copies, on the CPU.
//!
//! The output is split into element ranges across the pool. A thread walks its
//! range row by row along the innermost axis of the step's `broadcast.Walk`, which
//! the compiler worked out: along it every operand is either contiguous or one
//! repeated element, so each row is one vectorized `pointwise.row`.

const std = @import("std");
const backend_mod = @import("../../backend.zig");
const types = @import("../../types.zig");
const broadcast = @import("../../broadcast.zig");
const pointwise = @import("../kernels/pointwise.zig");
const thread_pool = @import("../../../runtime/thread_pool.zig");
const tensor_store = @import("../../../runtime/tensor_store.zig");
const exec_utils = @import("utils.zig");
const executable = @import("../../../runtime/executable.zig");

const BackendError = types.BackendError;
const ExecuteProgramError = backend_mod.ExecuteProgramError;
const MapOp = executable.MapOp;

pub fn execMap(
    pool: ?*thread_pool.ThreadPool,
    thread_count: usize,
    s: *const executable.StepMap,
    store: tensor_store.TensorStore,
) ExecuteProgramError!void {
    // One instantiation per op, so the rest knows how many operands it has.
    return switch (s.op) {
        .unary => |u| switch (u) {
            inline else => |cu| execOp(.{ .unary = cu }, pool, thread_count, s, store),
        },
        .binary => |b| switch (b) {
            inline else => |cb| execOp(.{ .binary = cb }, pool, thread_count, s, store),
        },
        .gate => |g| switch (g) {
            inline else => |cg| execOp(.{ .gate = cg }, pool, thread_count, s, store),
        },
        .where => execOp(.where, pool, thread_count, s, store),
        .cast => execOp(.cast, pool, thread_count, s, store),
    };
}

fn execOp(
    comptime op: MapOp,
    pool: ?*thread_pool.ThreadPool,
    thread_count: usize,
    s: *const executable.StepMap,
    store: tensor_store.TensorStore,
) ExecuteProgramError!void {
    const out = try store.acquireMut(s.out);
    defer store.releaseMut(out.token);
    const arity = comptime op.arity();
    var job: Job = .{ .walk = &s.walk, .out = out.bytes, .in = undefined, .dtype = undefined, .out_dtype = out.dtype };
    // Of each input only its bytes and dtype are needed, and its lease until the
    // step is done; a failed acquire releases the ones before it.
    var tokens: [arity]usize = undefined;
    var held: usize = 0;
    defer for (tokens[0..held]) |t| store.releaseConst(t);
    // A `where`'s condition is i32; its values carry the dtype.
    const first_value = if (op == .where) 1 else 0;
    inline for (0..arity) |k| {
        const in = try store.acquireConst(s.in[k]);
        tokens[k] = in.token;
        held = k + 1;
        job.in[k] = in.bytes;
        if (k == first_value) job.dtype = in.dtype;
    }
    const n = s.walk.elems();
    if (n == 0) return;
    // The largest element either side, so a range never splits one.
    const eb = @max(out.dtype.info().block_bytes, job.dtype.info().block_bytes);
    return job.run(op, pool, thread_count, n, eb);
}

const Job = struct {
    walk: *const broadcast.Walk,
    out: []u8,
    in: [3][]const u8,
    /// The value operands' dtype (a `where`'s condition is always i32).
    dtype: types.DType,
    out_dtype: types.DType,

    fn run(self: *const Job, comptime op: MapOp, pool: ?*thread_pool.ThreadPool, thread_count: usize, n: usize, eb: usize) ExecuteProgramError!void {
        return switch (self.dtype) {
            .f32 => self.runTyped(op, f32, pool, thread_count, n, eb),
            .f16 => if (comptime acceptsF16(op)) self.runTyped(op, f16, pool, thread_count, n, eb) else BackendError.InvalidArgument,
            .i32 => if (comptime acceptsI32(op)) self.runTyped(op, i32, pool, thread_count, n, eb) else BackendError.InvalidArgument,
            else => BackendError.InvalidArgument,
        };
    }

    fn runTyped(self: *const Job, comptime op: MapOp, comptime T: type, pool: ?*thread_pool.ThreadPool, thread_count: usize, n: usize, eb: usize) ExecuteProgramError!void {
        if (op == .cast) return switch (self.out_dtype) {
            .f32 => self.runAs(op, T, f32, pool, thread_count, n, eb),
            .f16 => self.runAs(op, T, f16, pool, thread_count, n, eb),
            .i32 => self.runAs(op, T, i32, pool, thread_count, n, eb),
            else => BackendError.InvalidArgument,
        };
        const O = comptime switch (op) {
            .binary => |b| if (b.isComparison()) i32 else T,
            else => T,
        };
        return self.runAs(op, T, O, pool, thread_count, n, eb);
    }

    fn runAs(self: *const Job, comptime op: MapOp, comptime T: type, comptime O: type, pool: ?*thread_pool.ThreadPool, thread_count: usize, n: usize, eb: usize) ExecuteProgramError!void {
        const Ctx = struct {
            job: *const Job,
            fn body(c: @This(), lo: usize, hi: usize, _: usize) BackendError!void {
                c.job.range(op, T, O, lo, hi);
            }
        };
        return exec_utils.parallelRange(BackendError, pool, thread_count, n, eb, Ctx{ .job = self }, Ctx.body);
    }

    /// Output elements `[lo, hi)`, one row run at a time.
    fn range(self: *const Job, comptime op: MapOp, comptime T: type, comptime O: type, lo: usize, hi: usize) void {
        const w = self.walk;
        const r: usize = w.rank;
        const operands = comptime op.arity();
        const out: [*]align(1) O = @ptrCast(self.out.ptr);
        // A `where`'s condition is operand 0, read as i32; its values follow.
        const first = if (op == .where) 1 else 0;

        // A same-shape op, or one against single elements: one row.
        if (r == 1) {
            var off: [3]usize = undefined;
            inline for (0..operands) |k| off[k] = lo * w.strides[k][0];
            var xs: [3]pointwise.Operand(T) = undefined;
            inline for (first..operands) |k| xs[k - first] = self.operand(T, k, off);
            const cond = if (op == .where) self.operand(i32, 0, off) else undefined;
            return pointwise.row(op, T, O, out + lo, xs, cond, hi - lo);
        }

        // Where `lo` falls, and each operand's offset there. Axis 0 is innermost.
        var coord: [broadcast.max_rank]usize = undefined;
        var off: [3]usize = @splat(0);
        var rem = lo;
        for (0..r) |d| {
            coord[d] = rem % w.dims[d];
            rem /= w.dims[d];
            for (0..operands) |k| off[k] += coord[d] * w.strides[k][d];
        }

        const inner: usize = w.dims[0];
        var pos = lo;
        while (pos < hi) {
            const len = @min(inner - coord[0], hi - pos);
            var xs: [3]pointwise.Operand(T) = undefined;
            inline for (first..operands) |k| xs[k - first] = self.operand(T, k, off);
            const cond = if (op == .where) self.operand(i32, 0, off) else undefined;
            pointwise.row(op, T, O, out + pos, xs, cond, len);
            pos += len;
            if (pos >= hi) break;

            // Next row: carry into the outer axes.
            for (0..operands) |k| off[k] += len * w.strides[k][0];
            coord[0] += len;
            var a: usize = 0;
            while (coord[a] == w.dims[a] and a + 1 < r) : (a += 1) {
                for (0..operands) |k| off[k] -= @as(usize, w.dims[a]) * w.strides[k][a];
                coord[a] = 0;
                coord[a + 1] += 1;
                for (0..operands) |k| off[k] += w.strides[k][a + 1];
            }
        }
    }

    /// Operand `k` at offset `off[k]`, walked or repeated along the row.
    fn operand(self: *const Job, comptime T: type, k: usize, off: [3]usize) pointwise.Operand(T) {
        const base: [*]align(1) const T = @ptrCast(self.in[k].ptr);
        return .{ .ptr = base + off[k], .step = self.walk.strides[k][0] };
    }
};

fn acceptsF16(comptime op: MapOp) bool {
    return op != .gate;
}

fn acceptsI32(comptime op: MapOp) bool {
    return switch (op) {
        .unary, .gate => false,
        .binary, .where, .cast => true,
    };
}

/// A same-shape copy: one memcpy, split across the pool.
pub fn execCopy(
    pool: ?*thread_pool.ThreadPool,
    thread_count: usize,
    s: executable.StepCopy,
    store: tensor_store.TensorStore,
) ExecuteProgramError!void {
    const dst = try store.acquireMut(s.dst);
    defer store.releaseMut(dst.token);
    const src = try store.acquireConst(s.src);
    defer store.releaseConst(src.token);
    if (dst.dtype != src.dtype or dst.bytes.len != src.bytes.len) return BackendError.InvalidArgument;
    const Ctx = struct {
        dst: []u8,
        src: []const u8,
        fn run(c: @This(), lo: usize, hi: usize, _: usize) BackendError!void {
            @memcpy(c.dst[lo..hi], c.src[lo..hi]);
        }
    };
    return exec_utils.parallelRange(BackendError, pool, thread_count, dst.bytes.len, 1, Ctx{ .dst = dst.bytes, .src = src.bytes }, Ctx.run);
}

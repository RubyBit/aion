// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! Re-lay a q8 matmul weight into the order a decode matvec reads it in, as
//! `[N, K]`, and read it through a transpose: `MatMul(a, transpose(laid))`, which
//! lowering turns into a contraction against its rows (`program/matmul_folds.zig`).
//! A batched weight is a stack of matrices, each re-laid on its own.
//!
//! Not an optional pass: the quantized kernels read a weight in no other order.
//!
//! Two changes, both pure byte permutations of the same blocks:
//!
//! 1. *Transposed.* A q8 `[K, N]` matmul-B holds its blocks block-major,
//!    `[K/32][N]`: the blocks one output column needs are `N * 34` bytes apart.
//!    A matvec reading them either strides — re-reading each cache line once per
//!    column group — or gives up register-resident sums. Transposed to `[N, K]`
//!    it is one unbroken run per column and gets both. Measured on 257 MB of
//!    weights, one core: 30 GB/s block-major against 60 GB/s as `[N, K]`.
//! 2. *Grouped* (`types.QuantBlockOrder`). Rows still sit a whole row apart,
//!    so a kernel computing several walks several streams, and an integer dot
//!    gives one row per lane only if the rows' bytes share a vector. Grouping as
//!    many rows as the target's dot has lanes gives both: one stream, and the
//!    per-block scaling paid once for the group. The target names the grouping
//!    its kernel reads (`Target.quant_block_order`). Zero rows fill up the last
//!    group, so every width gets it.
//!
//! The weight itself is unchanged: both forms block along the same reduction
//! axis in the same groups of 32 with the same scales, so nothing is requantized
//! and `test_opt.zig` checks each block arrives whole.

const std = @import("std");
const builtin = @import("builtin");

const graph_mod = @import("../graph.zig");
const manager_mod = @import("../../storage/manager.zig");
const derived = @import("../../storage/derived.zig");
const types = @import("../../backend/types.zig");
const rewriter_mod = @import("rewriter.zig");
const target_mod = @import("../target.zig");
const matmul_folds = @import("../program/matmul_folds.zig");
const thread_pool = @import("../../runtime/thread_pool.zig");

const Graph = graph_mod.Graph;
const Node = graph_mod.Node;
const ValueId = graph_mod.ValueId;
const Rewriter = rewriter_mod.Rewriter;
const StorageManager = manager_mod.StorageManager;
const Tensor = @import("../../storage/storage.zig").Tensor;
const TensorId = manager_mod.TensorId;
const Target = target_mod.Target;

pub const Error = graph_mod.GraphError || manager_mod.StorageError;

/// A `MatMul` whose B is a stored quantized weight.
const Cand = struct {
    weight: TensorId,
    /// B is `[.., n, k]` already, read through a transpose; the re-lay only has to
    /// interleave it.
    already_nt: bool,
};

pub const Rule = struct {
    mgr: *StorageManager,
    target: Target,
    /// Every transpose's source, so a matmul over `wᵀ` is seen to read `w`.
    sources: *const matmul_folds.Sources,

    pub fn run(self: Rule, rw: *Rewriter) Error!void {
        var workers: Workers = .{ .threads = self.mgr.bulk_threads };
        defer workers.deinit();

        // A row lookup of a weight a matmul re-lays reads the re-laid copy too, so
        // the source is left unread and freed instead of kept beside it.
        var laid_rows: std.hash_map.Auto(TensorId, void) = .empty;
        defer laid_rows.deinit(rw.gpa);
        for (rw.input()) |node| {
            const c = candidate(rw.g, self.mgr, self.target, self.sources, node) orelse continue;
            if (c.already_nt) laid_rows.put(rw.gpa, c.weight, {}) catch return Error.OutOfMemory;
        }

        var changed = false;
        for (rw.input()) |node| {
            if (lookupTable(rw.g, node)) |table| if (laid_rows.contains(table)) {
                const t = try self.mgr.getConst(table);
                const laid = try relayoutWith(rw.gpa, self.mgr, self.target, table, &workers);
                const weight = try rw.bound(t.dtype, t.shape, @intCast(laid));
                try rw.add(.{ .op = node.op, .inputs = try rw.ids(&.{ weight, node.inputs[1] }), .output = node.output });
                changed = true;
                continue;
            };
            const c = candidate(rw.g, self.mgr, self.target, self.sources, node) orelse {
                try rw.add(node);
                continue;
            };
            const laid = try relayoutWith(rw.gpa, self.mgr, self.target, c.weight, &workers);
            const t = try self.mgr.getConst(laid);
            const rank: usize = t.rank;
            var read_shape: [Graph.MAX_RANK]usize = undefined;
            @memcpy(read_shape[0..rank], t.shape);
            std.mem.swap(usize, &read_shape[rank - 2], &read_shape[rank - 1]);
            const weight = try rw.bound(t.dtype, t.shape, @intCast(laid));
            const read = try rw.value(t.dtype, read_shape[0..rank]);
            try rw.add(.{ .op = .transpose(rank), .inputs = try rw.ids(&.{weight}), .output = read });
            try rw.add(.{
                .op = node.op,
                .inputs = try rw.ids(&.{ node.inputs[0], read }),
                .output = node.output,
                .extra_outputs = node.extra_outputs,
            });
            changed = true;
        }
        if (!changed) rw.keepAll();
    }
};

/// The stored table an embedding-shaped row lookup reads, if it reads one.
fn lookupTable(g: *const Graph, node: Node) ?TensorId {
    const gather = switch (node.op) {
        .Gather => |x| x,
        else => return null,
    };
    if (node.inputs.len != 2 or gather.batch_dims != 0) return null;
    const table = g.values.items[@intCast(node.inputs[0])];
    if (table.shape.len != 2 or (gather.axis != 0 and gather.axis != -2)) return null;
    return @intCast(table.external orelse return null);
}

fn candidate(g: *const Graph, mgr: *const StorageManager, target: Target, sources: *const matmul_folds.Sources, node: Node) ?Cand {
    if (node.op != .MatMul or node.inputs.len != 2) return null;
    // A matmul over `wᵀ` already contracts against `w`'s rows; it still wants
    // them interleaved, which is the other half of what this pass does.
    const b_value: ValueId, const already_nt = if (sources.get(node.inputs[1])) |w| .{ w, true } else .{ node.inputs[1], false };
    const weight: TensorId = @intCast(g.values.items[@intCast(b_value)].external orelse return null);
    const t = mgr.getConst(weight) catch return null;
    if (t.dtype != .q8_0 or t.rank < 2 or t.block_order != .row_major) return null;
    if (t.quant_axis != t.rank - @as(u8, if (already_nt) 1 else 2)) return null;
    // `[.., n, k]` already, so only the interleave is left to do.
    if (already_nt and target.quant_block_order == .row_major) return null;
    return .{ .weight = weight, .already_nt = already_nt };
}

/// Bytes of rows re-laid per step when the rows have to be staged on the host: the
/// most of a weight held twice at once. Small under test, so test-sized weights span
/// several steps.
const relayout_step_bytes: usize = if (builtin.is_test) 512 else 16 << 20;

/// Rows a worker claims at a time: enough bytes that claiming costs nothing next to
/// the copy.
const relayout_grain_bytes: usize = 256 << 10;

/// The pool one pass's relayouts share, made on the first one that can use it. A
/// weight is re-laid once per (source, order, device), so most compiles never make it.
const Workers = struct {
    threads: usize,
    pool: ?thread_pool.ThreadPool = null,

    fn get(self: *Workers, gpa: std.mem.Allocator) ?*thread_pool.ThreadPool {
        if (self.threads < 2) return null;
        if (self.pool == null) self.pool = thread_pool.ThreadPool.init(gpa, .{ .thread_count = self.threads }) catch return null;
        return &self.pool.?;
    }

    fn deinit(self: *Workers) void {
        if (self.pool) |*p| p.deinit();
    }
};

/// Rows `[first, first + count)` of a relayout: each result row gathers its blocks
/// from the source through `view` and stores them through its order. Rows touch
/// disjoint bytes of `dst` (a group's rows interleave, but never on the same byte),
/// so any split of them across threads is exact.
const RelayJob = struct {
    dst: []u8,
    src: []const u8,
    view: derived.View,
    /// The result row `dst` starts at, and the source block `src` starts at.
    first: usize,
    base: usize,

    fn rows(self: *const RelayJob, lo: usize, hi: usize) void {
        const bb = self.view.block_bytes;
        for (lo..hi) |r| {
            for (0..self.view.blocks) |kb| {
                const from = (self.view.sourceAt(self.first + r, kb) - self.base) * bb;
                self.view.order.storeBlock(self.dst, self.view.blocks, r, kb, self.src[from..][0..bb]);
            }
        }
    }

    fn run(raw: *anyopaque, lo: usize, hi: usize, _: usize) void {
        rows(@ptrCast(@alignCast(raw)), lo, hi);
    }
};

/// A q8 `[.., K, N]` matmul-B as `[.., N, K]` blocked along its last axis, or an
/// `[.., N, K]` one interleaved, without requantization. Memoized by source, order, and
/// device: a quantized weight's order is fixed once laid out, and a tensor lives on one
/// device.
pub fn relayout(
    gpa: std.mem.Allocator,
    mgr: *StorageManager,
    target: Target,
    source: TensorId,
) Error!TensorId {
    var workers: Workers = .{ .threads = mgr.bulk_threads };
    defer workers.deinit();
    return relayoutWith(gpa, mgr, target, source, &workers);
}

fn relayoutWith(
    gpa: std.mem.Allocator,
    mgr: *StorageManager,
    target: Target,
    source: TensorId,
    workers: *Workers,
) Error!TensorId {
    const src = try mgr.getConst(source);
    const info = src.dtype.info();
    const rank: usize = src.rank;
    if (src.dtype != .q8_0 or rank < 2 or src.quant_axis + 2 < rank) return Error.InvalidArgument;

    // Blocked along the last axis it is `[n, k]` already, and only needs the interleave.
    const from_nt = src.quant_axis == rank - 1;
    const k: usize = src.shape[src.quant_axis];
    const n: usize = src.shape[2 * rank - 3 - src.quant_axis];

    const order = target.quant_block_order;
    if (from_nt and order == .row_major) return Error.InvalidArgument;
    if (mgr.derivedFind(order, target.device, source)) |tid| return tid;

    var shape: [Graph.MAX_RANK]usize = undefined;
    @memcpy(shape[0..rank], src.shape);
    shape[rank - 2] = n;
    shape[rank - 1] = k;
    var matrices: usize = 1;
    for (src.shape[0 .. rank - 2]) |d| matrices *= d;

    const blocks: usize = info.blocks(k);
    const bb: usize = info.block_bytes;
    const row_bytes = blocks * bb;
    // Every byte of the result is written below, so it starts unfilled.
    const opts: Tensor.InitOptions = .{ .quant_axis = @intCast(rank - 1), .block_order = order, .zero_fill = false };
    // Made where it will be read, so a device target never stages the whole copy. A
    // derived weight is a weight, so it lives in the model's (root) store.
    const weights = mgr.root();
    const out = if (weights.deviceMemoryFor(target.device) != null)
        try weights.createDeviceTensor(src.dtype, shape[0..rank], opts, target.device)
    else
        try weights.createTensor(src.dtype, shape[0..rank], opts);
    const view: derived.View = .{ .matrices = matrices, .blocks = blocks, .cols = n, .block_bytes = bb, .transposed = !from_nt, .order = order };
    const pool = workers.get(gpa);

    // A host source is read where it lies (the mapped file, for a loaded model). One on a
    // device is staged a step of rows at a time from `[n, k]`, or whole from `[k, n]`,
    // whose rows are strided; one folded into another derived weight, always whole.
    const g = order.groupRows();
    const has_bytes = try mgr.tensorHasBacking(source);
    const stepped = has_bytes and from_nt and src.device.kind != .cpu;
    const step_rows = if (stepped) @max(g, relayout_step_bytes / row_bytes / g * g) else n;
    const on_host = has_bytes and src.device.kind == .cpu;
    const in_buf: []u8 = if (on_host) &.{} else gpa.alloc(u8, if (stepped) @min(step_rows, n) * row_bytes else view.bytes()) catch return Error.OutOfMemory;
    defer gpa.free(in_buf);
    if (!on_host and !stepped) try mgr.readPackedAtPlacement(source, in_buf);
    const whole: []const u8 = if (on_host) (try mgr.backingConst(source)).data[0..view.bytes()] else in_buf;
    // A host result is written in place; a device one is staged a step at a time.
    const out_t = try mgr.getMut(out);
    const host = out_t.device.kind == .cpu;
    const dev_step = if (host) 0 else @max(g, relayout_step_bytes / row_bytes / g * g);
    const out_buf: []u8 = if (host) &.{} else gpa.alloc(u8, @min(dev_step, order.wholeGroups(n)) * row_bytes) catch return Error.OutOfMemory;
    defer if (!host) gpa.free(out_buf);

    for (0..matrices) |z| {
        const from = z * view.matrixBytes();
        const to = z * view.resultMatrixBytes();
        var first: usize = 0;
        while (first < n) {
            const count = @min(if (host) step_rows else @min(step_rows, dev_step), n - first);
            const base = if (stepped) first * blocks else 0;
            if (stepped) try mgr.readAtPlacement(source, from + base * bb, in_buf[0 .. count * row_bytes]);
            // Through the order: the step starts on a group, so its offsets are the result's.
            const stored = order.wholeGroups(count);
            const dst = if (host) out_t.data[to + first * row_bytes ..][0 .. stored * row_bytes] else out_buf[0 .. stored * row_bytes];
            if (stored != count) @memset(dst[(stored - g) * row_bytes ..], 0);
            const job: RelayJob = .{ .dst = dst, .src = if (stepped) in_buf else whole[from..], .view = view, .first = first, .base = base };
            if (pool) |p| {
                p.parallelForDynamic(@ptrCast(@constCast(&job)), count, @max(1, relayout_grain_bytes / row_bytes), RelayJob.run);
            } else {
                RelayJob.rows(&job, 0, count);
            }
            if (!host) try mgr.writeAtPlacement(out, to + first * row_bytes, dst);
            first += count;
        }
    }

    try mgr.derivedRecord(target.device, out, source, view);
    return out;
}

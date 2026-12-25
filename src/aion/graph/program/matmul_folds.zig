// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! The views a matmul reads in place instead of having them copied.
//!
//! - *A transposed B.* A model says `a @ bᵀ` as `MatMul(a, transpose(b))`, and
//!   that is all the graph (and a package) ever holds. Lowering is where it becomes
//!   the NT step, reading `b` as it is stored. That is lowering's to decide, not an
//!   optional pass's: a quantized `b` has no transposed form, since its blocks run
//!   along K, so only a kernel reading its rows can use it.
//! - *A permuted A* that keeps K last, such as heads moved ahead of time
//!   (`[B, T, H, D] -> [B, H, T, D]`). Every row of A is then still one contiguous
//!   run, just further apart, so the step reads the permute's source through a row
//!   stride and a batch stride (`StepMatMul.a_strides`). That takes A's batch axes
//!   flattening to one stride, which holds whenever all but one of them are 1.
//!
//! A view that only folding matmuls read is never lowered. It gets no tensor, and
//! none of its readers wants one. A view something else reads lowers as it always
//! did.

const std = @import("std");

const graph_mod = @import("../graph.zig");

const Graph = graph_mod.Graph;
const Node = graph_mod.Node;
const ValueId = graph_mod.ValueId;

pub const Error = error{OutOfMemory};

/// Every transpose's source, graph-wide: a weight is transposed once at the top
/// level and read inside a `Loop` body.
pub const Sources = std.hash_map.Auto(ValueId, ValueId);

pub fn transposeSources(gpa: std.mem.Allocator, g: *const Graph) Error!Sources {
    var sources: Sources = .empty;
    errdefer sources.deinit(gpa);
    try noteTransposes(gpa, &sources, g.nodes.items);
    for (g.regions.items) |region| try noteTransposes(gpa, &sources, region.nodes);
    return sources;
}

fn noteTransposes(gpa: std.mem.Allocator, sources: *Sources, nodes: []const Node) Error!void {
    for (nodes) |node| {
        if (!node.op.isTranspose()) continue;
        try sources.put(gpa, node.output, node.inputs[0]);
    }
}

/// A permuted A as a matmul reads it: `src` through these strides, in elements.
pub const PermutedA = struct {
    src: ValueId,
    /// Between consecutive batches of A, flattened; 0 when there is one batch.
    batch: usize,
    /// Between consecutive rows of A.
    row: usize,
};

pub const Folds = struct {
    /// Every transpose's source (the B fold), graph-wide.
    transposes: Sources,
    /// Every K-keeping permute's node (the A fold), by its output.
    permutes: std.hash_map.Auto(ValueId, Node) = .empty,
    /// The views something other than a folding matmul reads.
    still_read: std.hash_map.Auto(ValueId, void) = .empty,

    pub fn init(gpa: std.mem.Allocator, g: *const Graph) Error!Folds {
        var self: Folds = .{ .transposes = try transposeSources(gpa, g) };
        errdefer self.deinit(gpa);
        try self.notePermutes(gpa, g.nodes.items);
        for (g.regions.items) |region| try self.notePermutes(gpa, region.nodes);
        try self.noteReads(gpa, g, g.nodes.items, g.outputs.items);
        for (g.regions.items) |region| try self.noteReads(gpa, g, region.nodes, region.outputs);
        return self;
    }

    pub fn deinit(self: *Folds, gpa: std.mem.Allocator) void {
        self.transposes.deinit(gpa);
        self.permutes.deinit(gpa);
        self.still_read.deinit(gpa);
    }

    /// The `[N, K]` value `node` contracts against the rows of, if it is a matmul
    /// that lowers to the NT step.
    pub fn rowsOf(self: *const Folds, g: *const Graph, node: Node) ?ValueId {
        return rows(g, &self.transposes, node);
    }

    /// The permuted A `node` reads in place, if it is a matmul that does.
    pub fn permutedA(self: *const Folds, g: *const Graph, node: Node) ?PermutedA {
        if (node.op != .MatMul) return null;
        const permute = self.permutes.get(node.inputs[0]) orelse return null;
        const b = g.values.items[@intCast(node.inputs[1])];
        // The NT step takes one matrix's rows of A as a single run.
        if (rows(g, &self.transposes, node) != null and !graph_mod.isBatched(b.shape)) return null;
        // Rows a weight's blocks run past are padded, which is a copy already.
        const k = b.shape[b.shape.len - 2];
        if ((b.dtype orelse return null).info().wholeBlocks(k) != k) return null;
        return readsInPlace(g, permute, node);
    }

    /// Whether `node` is a view that folds away with its readers.
    pub fn vanishes(self: *const Folds, node: Node) bool {
        const folds = node.op.isTranspose() or self.permutes.contains(node.output);
        return folds and !self.still_read.contains(node.output);
    }

    fn notePermutes(self: *Folds, gpa: std.mem.Allocator, nodes: []const Node) Error!void {
        for (nodes) |node| switch (node.op) {
            .ViewPermute => |pm| if (pm.perm.len >= 2 and pm.perm[pm.perm.len - 1] == pm.perm.len - 1) {
                try self.permutes.put(gpa, node.output, node);
            },
            else => {},
        };
    }

    fn noteReads(self: *Folds, gpa: std.mem.Allocator, g: *const Graph, nodes: []const Node, outputs: []const ValueId) Error!void {
        for (nodes) |node| {
            const folds_b = rows(g, &self.transposes, node) != null;
            const folds_a = self.permutedA(g, node) != null;
            for (node.inputs, 0..) |in, slot| {
                if ((folds_b and slot == 1) or (folds_a and slot == 0)) continue;
                if (self.transposes.contains(in) or self.permutes.contains(in)) try self.still_read.put(gpa, in, {});
            }
        }
        for (outputs) |out| {
            if (self.transposes.contains(out) or self.permutes.contains(out)) try self.still_read.put(gpa, out, {});
        }
    }
};

/// `matmul`'s A, the output of the K-keeping `permute`, as strides into the
/// permute's source: when A is a float, does not broadcast against the output's
/// batch, and its batch axes flatten to one stride.
fn readsInPlace(g: *const Graph, permute: Node, matmul: Node) ?PermutedA {
    const perm = permute.op.ViewPermute.perm;
    const src = g.values.items[@intCast(permute.inputs[0])];
    const out = g.values.items[@intCast(matmul.output)];
    const dt = src.dtype orelse return null;
    if (dt != .f32 and dt != .f16) return null;
    const rank = perm.len;
    if (src.shape.len != rank or out.shape.len != rank) return null;

    var src_stride: [max_rank]usize = undefined;
    if (rank > max_rank) return null;
    var acc: usize = 1;
    var d = rank;
    while (d > 0) {
        d -= 1;
        src_stride[d] = acc;
        acc *= src.shape[d];
    }

    // Walk the batch axes innermost first; size-1 ones place nothing.
    var batch: usize = 0;
    var next: usize = 0; // the stride the next outer kept axis must have
    var i = rank - 2;
    while (i > 0) {
        i -= 1;
        const dim = src.shape[perm[i]];
        if (dim != out.shape[i]) return null;
        if (dim == 1) continue;
        const stride = src_stride[perm[i]];
        if (batch == 0) {
            batch = stride;
        } else if (stride != next) return null;
        next = stride * dim;
    }
    return .{ .src = permute.inputs[0], .batch = batch, .row = src_stride[perm[rank - 2]] };
}

const max_rank: usize = 8;

/// The `[.., N, K]` operand a matmul over `bᵀ` contracts against, when the NT step
/// takes it: f32 A with a q8_0 or rank-2 f32 B, or both f16 with a rank-2 B. A float B
/// gains too: its transpose would otherwise be copied every run.
pub fn rows(g: *const Graph, sources: *const Sources, node: Node) ?ValueId {
    if (node.op != .MatMul) return null;
    const b = sources.get(node.inputs[1]) orelse return null;
    const a_v = g.values.items[@intCast(node.inputs[0])];
    const b_v = g.values.items[@intCast(b)];
    return switch (b_v.dtype orelse return null) {
        .q8_0 => if (a_v.dtype == .f32) b else null,
        .f32, .f16 => |float| if (b_v.shape.len == 2 and a_v.dtype == float) b else null,
        else => null,
    };
}

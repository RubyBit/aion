// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! Which nodes may write over the input they start from.
//!
//! A scatter's output is its data with some of it replaced, and a loop's carries
//! start as its initial values and change every trip. When such a node is the only
//! reader of the value it starts from, nothing can tell whether it changes that
//! value's buffer or a copy of it, so it changes the buffer itself. Otherwise the
//! node gets a copy, and the value stays what it was: where something else reads it,
//! where it is a graph output, where it is a weight every run shares, and where it was
//! made outside the region the node is in, which may run again.
//!
//! Inside a loop's body, its initial values name the carries, whose buffers are the
//! loop's own by then. The body reads them as it does the values it makes.
const std = @import("std");
const graph_mod = @import("../graph.zig");
const Graph = graph_mod.Graph;
const Node = graph_mod.Node;
const ValueId = graph_mod.ValueId;

pub const Error = error{OutOfMemory};

/// One list of nodes: the graph's, or a region's.
const List = struct {
    nodes: []const Node,
    outputs: []const ValueId,
    /// The initial values of the loop this is the body of, if it is one.
    carries: []const ValueId = &.{},
    /// Whether the values its nodes read may come from outside it.
    region: bool,

    fn carried(self: List, v: ValueId) bool {
        return std.mem.indexOfScalar(ValueId, self.carries, v) != null;
    }

    fn makes(self: List, v: ValueId) bool {
        for (self.nodes) |node| {
            if (node.output == v or std.mem.indexOfScalar(ValueId, node.extra_outputs, v) != null) return true;
        }
        return false;
    }
};

/// Per output value: true when the node that makes it may do so in the buffer of the
/// input it starts from. (A run's inputs can be written too: the runtime copies an
/// input a program writes before it runs.)
pub fn analyze(gpa: std.mem.Allocator, g: *const Graph) Error![]bool {
    const lists = try gpa.alloc(List, g.regions.items.len + 1);
    defer gpa.free(lists);
    lists[0] = .{ .nodes = g.nodes.items, .outputs = g.outputs.items, .region = false };
    for (lists[1..], g.regions.items) |*list, r| list.* = .{ .nodes = r.nodes, .outputs = r.outputs, .region = true };
    for (lists) |list| for (list.nodes) |node| switch (node.op) {
        .Loop => |lp| lists[@as(usize, @intCast(lp.body_region)) + 1].carries = node.inputs,
        else => {},
    };

    // Reads of each value, and a loop body's reads of its own carries.
    const n = g.values.items.len;
    const reads = try gpa.alloc(u32, n);
    defer gpa.free(reads);
    const carry_reads = try gpa.alloc(u32, n);
    defer gpa.free(carry_reads);
    @memset(reads, 0);
    @memset(carry_reads, 0);
    for (lists) |list| {
        for (list.nodes) |node| for (node.inputs) |v| {
            (if (list.carried(v)) carry_reads else reads)[@intCast(v)] += 1;
        };
        for (list.outputs) |v| (if (list.carried(v)) carry_reads else reads)[@intCast(v)] += 1;
    }

    const out = try gpa.alloc(bool, n);
    @memset(out, false);
    for (lists) |list| for (list.nodes) |node| {
        const starts: []const ValueId = switch (node.op) {
            .Scatter => node.inputs[0..1],
            .Loop => node.inputs,
            else => continue,
        };
        for (starts, 0..) |v, i| {
            const at: usize = @intCast(v);
            // A carry's one read outside the body is the loop's own.
            const alone = reads[at] == 1 and (if (list.carried(v)) carry_reads[at] == 1 else !list.region or list.makes(v));
            const made = if (i == 0) node.output else node.extra_outputs[i - 1];
            out[@intCast(made)] = alone and !g.values.items[at].external_is_param;
        }
    };
    return out;
}

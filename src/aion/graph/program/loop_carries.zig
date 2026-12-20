// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! Which loop initial values a loop may carry in place.
//!
//! A loop's carries start as its initial values and change every trip. When a
//! loop is the only reader of an initial value, nothing can tell whether the loop
//! changes that value's buffer or a copy of it, so it changes the buffer itself.
//! Otherwise (another node reads the value, it is a graph output, or it is a weight
//! every run shares) the loop gets a copy, and the value stays what it was.
//!
//! Inside a loop's body, its initial values name the carries, so those reads are
//! the loop's own and do not count.
const std = @import("std");
const graph_mod = @import("../graph.zig");
const Graph = graph_mod.Graph;
const Node = graph_mod.Node;
const ValueId = graph_mod.ValueId;

pub const Error = error{OutOfMemory};

/// Per value: true when the one loop starting from it may carry it in place.
/// A weight never is: every run shares it. (A run's inputs are bound values
/// too, but the runtime copies an input a program writes before it runs.)
pub fn inPlace(gpa: std.mem.Allocator, g: *const Graph) Error![]bool {
    const n = g.values.items.len;
    const reads = try gpa.alloc(u32, n);
    defer gpa.free(reads);
    @memset(reads, 0);

    // The initial values of the loop each region is the body of, if any.
    const body_inits = try gpa.alloc([]const ValueId, g.regions.items.len);
    defer gpa.free(body_inits);
    @memset(body_inits, &.{});
    noteBodies(body_inits, g.nodes.items);
    for (g.regions.items) |region| noteBodies(body_inits, region.nodes);

    count(reads, g.nodes.items, g.outputs.items, &.{});
    for (g.regions.items, body_inits) |region, inits| count(reads, region.nodes, region.outputs, inits);

    const out = try gpa.alloc(bool, n);
    @memset(out, false);
    markLoops(out, reads, g, g.nodes.items);
    for (g.regions.items) |region| markLoops(out, reads, g, region.nodes);
    return out;
}

fn noteBodies(body_inits: [][]const ValueId, nodes: []const Node) void {
    for (nodes) |node| switch (node.op) {
        .Loop => |lp| body_inits[@intCast(lp.body_region)] = node.inputs,
        else => {},
    };
}

/// Count every read of a value by `nodes` and `outputs`, except a loop body's
/// reads of its own loop's initial values.
fn count(reads: []u32, nodes: []const Node, outputs: []const ValueId, own_inits: []const ValueId) void {
    for (nodes) |node| for (node.inputs) |v| {
        if (std.mem.indexOfScalar(ValueId, own_inits, v) == null) reads[@intCast(v)] += 1;
    };
    for (outputs) |v| {
        if (std.mem.indexOfScalar(ValueId, own_inits, v) == null) reads[@intCast(v)] += 1;
    }
}

fn markLoops(out: []bool, reads: []const u32, g: *const Graph, nodes: []const Node) void {
    for (nodes) |node| switch (node.op) {
        .Loop => for (node.inputs) |v| {
            const i: usize = @intCast(v);
            out[i] = reads[i] == 1 and !g.values.items[i].external_is_param;
        },
        else => {},
    };
}

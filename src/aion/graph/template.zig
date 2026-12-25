// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! A model's graph before its free dimensions are known.
//!
//! An input's axes and a view's attributes can be free lengths, so one template serves
//! every input size a model is run at. `specialize` resolves them to numbers and builds
//! a `Graph` whose lengths are all fixed, which inference then runs on.
//!
//! This is the one representation of "where a model's graph comes from". A parsed `.aion`
//! already is a template, and an authored Builder graph is snapshotted into one, so the
//! runtime specializes the same way for both instead of forking per source. That fork is
//! what this type exists to delete: the two paths differ only in who OWNS the records.
//!
//! The records are BORROWED. Whatever produced them keeps them alive for the template's
//! lifetime — a retained `Package` for a loaded model, an arena for a compiled one.
//! Deliberately not copied: a deep copy of a few thousand node records would buy uniform
//! ownership and nothing else, and the reading side cannot tell the difference.

const std = @import("std");

const graph_mod = @import("graph.zig");
const dim_mod = @import("dim.zig");
const diagnostic = @import("../diagnostic.zig");
const file = @import("../storage/aion_file.zig");
const manager_mod = @import("../storage/manager.zig");

const Graph = graph_mod.Graph;
const Dim = dim_mod.Dim;
const ValueId = graph_mod.ValueId;
const RegionId = graph_mod.RegionId;
const TensorId = manager_mod.TensorId;

pub const Error = graph_mod.GraphError || file.PackageError;

/// No parameter bound to this value. Matches `api/model/params.zig`.
pub const no_param: TensorId = std.math.maxInt(TensorId);

pub const Template = struct {
    values: []const file.ValueRecord,
    nodes: []const file.NodeRecord,
    regions: []const file.RegionRecord = &.{},
    /// Public input value ids in signature order.
    inputs: []const u32,
    /// Output value ids in signature order.
    outputs: []const u32,
    /// The table `Dim.formula` refers to.
    dim_exprs: []const dim_mod.Expr = &.{},
    dim_symbol_count: usize = 0,

    /// The axes of public input `index`.
    pub fn inputDims(self: Template, index: usize) []const Dim {
        return self.values[self.inputs[index]].dims;
    }

    /// The symbol an input's axis gives a size to, or null for a fixed axis. An input's
    /// free axis is always a plain symbol.
    pub fn inputSymbol(self: Template, dim: Dim) ?u32 {
        return self.dim_exprs[dim.formula orelse return null].symbol;
    }

    /// Build a concrete `Graph` for these symbol values and public-input shapes.
    ///
    /// `params` gives the tensor bound to each parameter value, indexed by value id
    /// (`no_param` elsewhere) — the one thing a template cannot carry itself, because a
    /// weight can be retargeted after load. `input_shapes` is the public inputs'
    /// concrete shapes concatenated in signature order; each input's rank comes from its
    /// own axes. `in_ids` and `out_ids` are filled with the graph value id of each
    /// public input and output.
    ///
    /// Public inputs are left UNBOUND: which slot they read is the runtime's decision
    /// (a shared recurrent-state slot, a device slot, or the caller's own tensor).
    pub fn specialize(
        self: Template,
        gpa: std.mem.Allocator,
        params: []const TensorId,
        symbols: []const u64,
        input_shapes: []const usize,
        in_ids: []ValueId,
        out_ids: []ValueId,
    ) Error!Graph {
        std.debug.assert(in_ids.len == self.inputs.len);
        std.debug.assert(out_ids.len == self.outputs.len);

        var g = Graph.init(gpa);
        errdefer g.deinit();
        const arena = g.arenaAlloc();

        // Every value up front, in template order, so a node's ids ARE the template's:
        // nothing downstream has to be remapped, and a region body can name a value a
        // later top-level node produces without the build order caring.
        var cursor: usize = 0;
        const optional = arena.alloc(?u64, symbols.len) catch return Error.OutOfMemory;
        for (symbols, 0..) |v, i| optional[i] = if (v == 0) null else v;
        const lengths = arena.alloc(?u64, self.dim_exprs.len) catch return Error.OutOfMemory;
        dim_mod.evaluate(self.dim_exprs, optional, lengths);

        var next_input: usize = 0;
        for (self.values, 0..) |rec, idx| {
            const id = try g.addValue();
            std.debug.assert(id == @as(ValueId, @intCast(idx)));
            switch (rec.source) {
                .public_input => {
                    const rank = rec.dims.len;
                    if (cursor + rank > input_shapes.len) return Error.InvalidArgument;
                    g.values.items[idx] = .{ .dtype = rec.dtype, .shape = try g.dupeShape(input_shapes[cursor..][0..rank]) };
                    cursor += rank;
                    if (next_input >= in_ids.len or self.inputs[next_input] != idx) return Error.InvalidArgument;
                    in_ids[next_input] = id;
                    next_input += 1;
                },
                .initializer => {
                    const shape = arena.alloc(usize, rec.dims.len) catch return Error.OutOfMemory;
                    for (rec.dims, shape) |d, *size| size.* = d.size;
                    g.values.items[idx] = .{ .dtype = rec.dtype, .shape = shape };
                    if (idx >= params.len or params[idx] == no_param) return Error.InvalidArgument;
                    try g.bindExternalParam(id, @intCast(params[idx]));
                },
                // Produced: dtype and shape come from inference, which runs at compile.
                .produced => {},
            }
        }
        if (next_input != in_ids.len) return Error.InvalidArgument;

        // Regions are built in dependency order, so their graph ids differ from the
        // template's; `region_map` is the only remapping `specialize` does.
        const built = arena.alloc(bool, self.regions.len) catch return Error.OutOfMemory;
        @memset(built, false);
        const region_map = arena.alloc(RegionId, self.regions.len) catch return Error.OutOfMemory;

        var ctx: Instantiate = .{
            .t = self,
            .g = &g,
            .arena = arena,
            .lengths = lengths,
            .built = built,
            .region_map = region_map,
        };
        for (self.nodes) |node| {
            try ctx.ensureRegions(node);
            try ctx.emit(node);
        }

        for (self.outputs, 0..) |vid, i| {
            if (vid >= self.values.len) return Error.InvalidArgument;
            out_ids[i] = @intCast(vid);
        }
        return g;
    }
};

/// The walk that materializes a template's nodes.
///
/// No case per op: the records hold `graph.Op` already, so all this does is resolve the
/// lengths a view can leave free, point control flow at the regions it built, and
/// append. The 32-arm conversion this replaced existed only because a package used to
/// carry its own op type.
const Instantiate = struct {
    t: Template,
    g: *Graph,
    arena: std.mem.Allocator,
    lengths: []const ?u64,
    built: []bool,
    region_map: []RegionId,

    /// Build every region `rec` names, and every region THOSE name, first. A region body
    /// is open between `beginRegion` and `endRegion`, and only one can be open at a time,
    /// so a nested body has to be complete before its parent's is started.
    fn ensureRegions(self: *Instantiate, rec: file.NodeRecord) Error!void {
        switch (rec.op) {
            .If => |iff| {
                try self.region(iff.then_region);
                try self.region(iff.else_region);
            },
            .Loop => |lp| try self.region(lp.body_region),
            else => {},
        }
    }

    fn emit(self: *Instantiate, rec: file.NodeRecord) Error!void {
        var op = rec.op;
        switch (op) {
            .ViewReshape => |*vr| vr.new_shape = try self.resolved("new_shape", vr.new_shape),
            .ViewSliceND => |*sl| {
                sl.starts = try self.resolved("starts", sl.starts);
                sl.lens = try self.resolved("lens", sl.lens);
            },
            .If => |*iff| {
                iff.then_region = try self.mapped(iff.then_region);
                iff.else_region = try self.mapped(iff.else_region);
            },
            .Loop => |*lp| lp.body_region = try self.mapped(lp.body_region),
            else => {},
        }
        try self.g.appendNode(op, rec.inputs, rec.output, rec.extra_outputs);
    }

    /// `dims` at this specialization's sizes. The template is shared across
    /// specializations, so they go in a fresh slice.
    fn resolved(self: *Instantiate, attr: []const u8, dims: []const Dim) Error![]const Dim {
        const out = self.arena.alloc(Dim, dims.len) catch return Error.OutOfMemory;
        for (dims, out, 0..) |d, *o, axis| o.* = .fixed(d.resolve(self.lengths) orelse {
            diagnostic.current().recordRule(attr, "InvalidLength", "a view's {s}[{d}] is below zero, or divides by zero, at these input sizes", .{ attr, axis });
            return Error.InvalidArgument;
        });
        return out;
    }

    fn mapped(self: *const Instantiate, template_region: u32) Error!u32 {
        if (template_region >= self.region_map.len) return Error.InvalidArgument;
        return self.region_map[template_region];
    }

    fn region(self: *Instantiate, id: u32) Error!void {
        const idx: usize = @intCast(id);
        if (idx >= self.t.regions.len) return Error.InvalidArgument;
        if (self.built[idx]) return;
        const rec = self.t.regions[idx];

        for (rec.nodes) |n| try self.ensureRegions(n);

        try self.g.beginRegion();
        for (rec.nodes) |n| try self.emit(n);
        self.region_map[idx] = try self.g.endRegion(rec.outputs);
        self.built[idx] = true;
    }
};

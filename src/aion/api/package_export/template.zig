// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! A Builder graph in symbolic form: the shared half of exporting a package and compiling
//! one in process.
//!
//! `buildPackage` adds the parameter BYTES and the file-only metadata on top of this;
//! `Context.compile` keeps just this. That split is the point — copying every weight out
//! of the store to serialize it, and back in to run it, is exactly the round trip an
//! in-process compile exists to avoid.

const std = @import("std");

const graph_mod = @import("../../graph/graph.zig");
const template_mod = @import("../../graph/template.zig");
const package_file = @import("../../storage/aion_file.zig");

const types_mod = @import("types.zig");
const collect_mod = @import("collect.zig");

const Builder = types_mod.Builder;
const NamedTensorRef = types_mod.NamedTensorRef;
const TensorId = types_mod.TensorId;
const Template = template_mod.Template;

/// A Builder graph's symbolic records, each slice individually owned so `buildPackage`
/// can hand them straight to a `Package`.
pub const Parts = struct {
    values: []package_file.ValueRecord,
    /// The store tensor for each parameter value; `template.no_param` elsewhere.
    ///
    /// The records deliberately do NOT carry this. A package names a slot in its own
    /// weight section instead, and that — where the bytes live — is the only thing the
    /// two forms of a template disagree about.
    params: []TensorId,
    nodes: []package_file.NodeRecord,
    regions: []package_file.RegionRecord,
    inputs: []package_file.NamedValue,
    outputs: []package_file.NamedValue,
    /// Value ids of `inputs` / `outputs`, which is what `Template` reads.
    input_values: []u32,
    output_values: []u32,
    debug_names: []package_file.DebugName,
    dim_symbols: []package_file.DimSymbol,
    dim_exprs: []package_file.DimExpr,
    /// Set by the caller after collecting: they come from compile options, not the graph.
    /// A package keeps the same two in its own sections.
    io_aliases: []package_file.IoAlias = &.{},
    input_roles: []package_file.InputRole = &.{},

    pub fn deinit(self: *Parts, allocator: std.mem.Allocator) void {
        collect_mod.freeValues(allocator, self.values);
        allocator.free(self.params);
        collect_mod.freeNodes(allocator, self.nodes);
        collect_mod.freeRegions(allocator, self.regions);
        collect_mod.freeNamedValues(allocator, self.inputs);
        collect_mod.freeNamedValues(allocator, self.outputs);
        allocator.free(self.input_values);
        allocator.free(self.output_values);
        collect_mod.freeDebugNames(allocator, self.debug_names);
        for (self.dim_symbols) |sym| allocator.free(sym.name);
        allocator.free(self.dim_symbols);
        allocator.free(self.dim_exprs);
        if (self.io_aliases.len != 0) allocator.free(self.io_aliases);
        if (self.input_roles.len != 0) allocator.free(self.input_roles);
        self.* = undefined;
    }

    pub fn view(self: Parts) Template {
        return .{
            .values = self.values,
            .nodes = self.nodes,
            .regions = self.regions,
            .inputs = self.input_values,
            .outputs = self.output_values,
            .dim_exprs = self.dim_exprs,
            .dim_symbol_count = self.dim_symbols.len,
        };
    }
};

/// Snapshot `builder`'s graph, free lengths and all, so the result serves every input
/// size the model is run at.
pub const Options = struct {
    /// Fail rather than inventing a name for an unnamed public input. A file's input
    /// names are its API, so `exportModel` requires them; an in-process compile is free
    /// to number them.
    require_input_names: bool = false,
};

pub fn collect(
    allocator: std.mem.Allocator,
    builder: *Builder,
    outputs: []const NamedTensorRef,
    opts: Options,
) !Parts {
    if (outputs.len == 0) return error.InvalidArgument;
    const graph = builder.innerGraph();

    const dim_symbols = try collectDimSymbols(allocator, graph);
    errdefer package_file.types.freeDimSymbols(allocator, dim_symbols);
    const dim_exprs = try allocator.dupe(package_file.DimExpr, graph.dims.exprs.items);
    errdefer allocator.free(dim_exprs);

    const values = try allocator.alloc(package_file.ValueRecord, graph.values.items.len);
    errdefer collect_mod.freeValues(allocator, values);
    const params = try allocator.alloc(TensorId, graph.values.items.len);
    errdefer allocator.free(params);
    @memset(params, template_mod.no_param);

    for (graph.values.items, 0..) |value, idx| {
        const dtype = value.dtype orelse return error.InvalidArgument;
        if (value.external) |ext| params[idx] = @intCast(ext);
        const source: package_file.ValueSource = if (value.producer != null)
            .produced
        else if (value.external != null) .initializer else .public_input;
        const shape = value.dims();
        values[idx] = .{
            .dtype = dtype,
            .source = source,
            .dims = try allocator.dupe(package_file.Dim, shape.slice()),
        };
    }

    const inputs = try collect_mod.collectInputs(allocator, builder, graph, opts.require_input_names);
    errdefer collect_mod.freeNamedValues(allocator, inputs);
    const outs = try collect_mod.collectOutputs(allocator, outputs);
    errdefer collect_mod.freeNamedValues(allocator, outs);
    const input_values = try valueIds(allocator, inputs);
    errdefer allocator.free(input_values);
    const output_values = try valueIds(allocator, outs);
    errdefer allocator.free(output_values);
    const debug_names = try collect_mod.collectDebugNames(allocator, builder, outputs);
    errdefer collect_mod.freeDebugNames(allocator, debug_names);
    const nodes = try collect_mod.collectNodes(allocator, graph);
    errdefer collect_mod.freeNodes(allocator, nodes);
    const regions = try collect_mod.collectRegions(allocator, graph);
    errdefer collect_mod.freeRegions(allocator, regions);

    return .{
        .values = values,
        .params = params,
        .nodes = nodes,
        .regions = regions,
        .inputs = inputs,
        .outputs = outs,
        .input_values = input_values,
        .output_values = output_values,
        .debug_names = debug_names,
        .dim_symbols = dim_symbols,
        .dim_exprs = dim_exprs,
    };
}

fn valueIds(allocator: std.mem.Allocator, named: []const package_file.NamedValue) ![]u32 {
    const out = try allocator.alloc(u32, named.len);
    for (named, 0..) |entry, i| out[i] = entry.value;
    return out;
}

/// The names of the graph's free lengths, in the order its formulas number them.
fn collectDimSymbols(allocator: std.mem.Allocator, graph: *const graph_mod.Graph) ![]package_file.DimSymbol {
    const out = try allocator.alloc(package_file.DimSymbol, graph.dims.symbols.items.len);
    errdefer allocator.free(out);
    for (graph.dims.symbols.items, out, 0..) |symbol, *slot, i| {
        errdefer for (out[0..i]) |done| allocator.free(done.name);
        slot.* = .{ .name = try allocator.dupe(u8, symbol.name) };
    }
    return out;
}

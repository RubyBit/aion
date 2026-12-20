// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! What every layer shares.
//!
//! A layer is its weights and its settings: a struct of `Tensor`s and options, built
//! as a literal. It holds nothing of any builder. Calling `forward` on a value binds
//! the layer's weights into that value's builder, under the layer's path, and adds
//! its ops there. Binding a tensor bound before gives the weight it was bound as,
//! so a layer called twice reads one weight, and a tensor two layers hold (a tied
//! embedding and output head) is one weight.
//!
//! A layer's path is its `name`, or, inside a layer that holds it, the field it sits
//! in. An unnamed layer adds no path of its own: its weights land in its caller's
//! scope, and two unnamed layers there name the same weight twice, which the builder
//! refuses. Nothing is ever numbered, so adding a layer renames no other weight.
//!
//! Each layer emits the ops its Python and Rust counterparts emit, in the same
//! order, so one model built in any of the three exports the same bytes.
const std = @import("std");

const api_builder = @import("../builder.zig");
const api_tensor = @import("../tensor.zig");
const types = @import("../../backend/types.zig");

pub const Builder = api_builder.Builder;
pub const TensorRef = api_builder.TensorRef;
pub const Tensor = api_tensor.Tensor;
pub const Context = api_builder.Context;
pub const Dim = Builder.Dim;
pub const DType = types.DType;
pub const Error = Builder.Error;

const max_rank = 8;

/// The scope a layer named `name` adds, or none for an unnamed one. Close it with
/// `leave`.
pub fn enter(bld: *Builder, name: ?[]const u8) Error!?Builder.Scope {
    const n = name orelse return null;
    return try bld.beginScope(n);
}

pub fn leave(bld: *Builder, scope: ?Builder.Scope) void {
    if (scope) |s| bld.endScope(s);
}

/// `layer`, named `field` unless it was named already: the path a layer held in
/// another one's field has.
pub fn at(layer: anytype, field: []const u8) @TypeOf(layer) {
    var out = layer;
    if (out.name == null) out.name = field;
    return out;
}

/// Bind `t` as the weight `name` of the layer whose scope is open, stored as
/// `dtype`: its own when null or the same, else a quantized type to quantize it to.
pub fn weight(bld: *Builder, t: Tensor, name: []const u8, dtype: ?DType) Error!TensorRef {
    const want = dtype orelse t.dtype;
    if (want == t.dtype) return bld.paramNamed(t, name, .{});
    if (!want.info().is_quantized) return Error.InvalidArgument;
    return bld.paramNamed(t, name, .{ .quantize = want });
}

/// `x`'s axes as authored: a free axis as its symbol, the others as their sizes.
pub const Dims = struct {
    buf: [max_rank]Dim = undefined,
    len: usize = 0,

    pub fn of(bld: *Builder, x: TensorRef) Error!Dims {
        const shape = bld.knownShape(x) orelse return Error.InvalidArgument;
        if (shape.len > max_rank) return Error.InvalidArgument;
        var out: Dims = .{ .len = shape.len };
        for (0..shape.len) |i| out.buf[i] = try bld.dimAt(x, i);
        return out;
    }

    pub fn slice(self: *const Dims) []const Dim {
        return self.buf[0..self.len];
    }
};

/// Reshape to `dims`, symbolic where any is: the op a binding's reshape adds.
pub fn reshape(bld: *Builder, x: TensorRef, dims: []const Dim) Error!TensorRef {
    for (dims) |d| if (d == .symbol) return bld.reshapeDims(x, dims);
    var shape: [max_rank]usize = undefined;
    if (dims.len > max_rank) return Error.InvalidArgument;
    for (dims, 0..) |d, i| shape[i] = d.size;
    return bld.reshape(x, shape[0..dims.len]);
}

/// Slice `lens` from `starts`, symbolic where any length is.
pub fn slice(bld: *Builder, x: TensorRef, starts: []const usize, lens: []const Dim) Error!TensorRef {
    for (lens) |d| if (d == .symbol) return bld.sliceDims(x, starts, lens);
    var sizes: [max_rank]usize = undefined;
    if (lens.len > max_rank) return Error.InvalidArgument;
    for (lens, 0..) |d, i| sizes[i] = d.size;
    return bld.slice(x, starts, sizes[0..lens.len]);
}

/// `len` entries of the last axis from `start`, every other axis whole.
pub fn sliceLast(bld: *Builder, x: TensorRef, start: usize, len: usize) Error!TensorRef {
    var dims = try Dims.of(bld, x);
    if (dims.len == 0) return Error.InvalidArgument;
    var starts: [max_rank]usize = @splat(0);
    starts[dims.len - 1] = start;
    dims.buf[dims.len - 1] = .{ .size = len };
    return slice(bld, x, starts[0..dims.len], dims.slice());
}

/// A tensor's shape, or `InvalidArgument` for an unknown one.
pub fn shapeOf(bld: *Builder, x: TensorRef) Error![]const usize {
    return bld.knownShape(x) orelse Error.InvalidArgument;
}

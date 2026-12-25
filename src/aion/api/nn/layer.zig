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
pub const DType = types.DType;
pub const Error = Builder.Error;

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

/// A tensor's shape, or `InvalidArgument` for an unknown one.
pub fn shapeOf(bld: *Builder, x: TensorRef) Error![]const usize {
    return bld.knownShape(x) orelse Error.InvalidArgument;
}

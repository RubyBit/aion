// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");
const layer = @import("layer.zig");

const Builder = layer.Builder;
const TensorRef = layer.TensorRef;
const Error = layer.Error;

/// Single-input layers in order, each feeding the next: `layers` is a tuple of them,
/// named by position (`block/0/weight`, `block/1/weight`).
///
/// ```zig
/// const mlp = nn.Sequential(@TypeOf(layers)){ .layers = layers, .name = "mlp" };
/// ```
pub fn Sequential(comptime Layers: type) type {
    const info = @typeInfo(Layers);
    if (info != .@"struct" or !info.@"struct".is_tuple) @compileError("nn.Sequential holds a tuple of layers");
    return struct {
        layers: Layers,
        name: ?[]const u8 = null,

        pub fn forward(self: @This(), bld: *Builder, x: TensorRef) Error!TensorRef {
            const scope = try layer.enter(bld, self.name);
            defer layer.leave(bld, scope);
            var cur = x;
            inline for (self.layers, 0..) |l, i| {
                cur = try named(l, std.fmt.comptimePrint("{d}", .{i})).forward(bld, cur);
            }
            return cur;
        }
    };
}

/// A layer at a field or position, unless it is one with no name to take.
fn named(l: anytype, field: []const u8) @TypeOf(l) {
    return if (comptime @hasField(@TypeOf(l), "name")) layer.at(l, field) else l;
}

/// `x + scale * body(x)`, `body` named `body`.
///
/// `scale` covers the macaron-Conformer convention of adding half a branch. It is a
/// shared one-element constant, so it costs one float for the whole model.
pub fn Residual(comptime Body: type) type {
    return struct {
        body: Body,
        scale: f32 = 1.0,
        name: ?[]const u8 = null,

        pub fn forward(self: @This(), bld: *Builder, x: TensorRef) Error!TensorRef {
            if (!std.math.isFinite(self.scale)) return Error.InvalidArgument;
            const scope = try layer.enter(bld, self.name);
            defer layer.leave(bld, scope);
            var y = try named(self.body, "body").forward(bld, x);
            if (self.scale != 1.0) y = try bld.mul(y, try bld.constant(self.scale));
            return bld.add(x, y);
        }
    };
}

// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");
const layer = @import("layer.zig");

const Builder = layer.Builder;
const TensorRef = layer.TensorRef;
const Tensor = layer.Tensor;
const Error = layer.Error;

/// `(x - mean) / sqrt(var + eps) * weight + bias` over the trailing dims.
///
/// Both weights are optional: a missing one is the builder's shared identity vector
/// (ones, zeros), so a scale-only norm and a parameterless one are this type too.
/// `normalized_shape` defaults to the weight's shape and is needed without one.
pub const LayerNorm = Norm(.layer, 1e-5);

/// `x / sqrt(mean(x^2) + eps) * weight + bias` over the trailing dims; as `LayerNorm`.
pub const RMSNorm = Norm(.rms, 1e-6);

fn Norm(comptime kind: enum { layer, rms }, comptime default_eps: f32) type {
    return struct {
        weight: ?Tensor = null,
        bias: ?Tensor = null,
        name: ?[]const u8 = null,
        eps: f32 = default_eps,
        normalized_shape: ?[]const usize = null,

        const Self = @This();

        pub fn forward(self: Self, bld: *Builder, x: TensorRef) Error!TensorRef {
            if (!(self.eps > 0) or !std.math.isFinite(self.eps)) return Error.InvalidArgument;
            const shape: []const usize = self.normalized_shape orelse
                (if (self.weight) |w| w.shape else return Error.InvalidArgument);
            var width: usize = 1;
            for (shape) |d| width = std.math.mul(usize, width, d) catch return Error.InvalidArgument;
            if (width == 0) return Error.InvalidArgument;

            const scope = try layer.enter(bld, self.name);
            defer layer.leave(bld, scope);
            const g = if (self.weight) |w| try layer.weight(bld, w, "weight", null) else try bld.ones(width);
            const b = if (self.bias) |w| try layer.weight(bld, w, "bias", null) else try bld.zeros(width);
            return switch (kind) {
                .layer => bld.layernorm(x, g, b, self.eps, shape),
                .rms => bld.rmsnorm(x, g, b, self.eps, shape),
            };
        }
    };
}

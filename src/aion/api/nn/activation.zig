// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const layer = @import("layer.zig");
const types = @import("../../backend/types.zig");

const Builder = layer.Builder;
const TensorRef = layer.TensorRef;
const Error = layer.Error;

/// The elementwise functions an `Activation` applies: the core's unary ops.
pub const Kind = types.UnaryOp;

/// A stateless activation, so it composes inside `Sequential`. It holds no weights,
/// so it adds no scope.
pub const Activation = struct {
    kind: Kind,

    pub fn forward(self: Activation, bld: *Builder, x: TensorRef) Error!TensorRef {
        return bld.unary(self.kind, x);
    }
};

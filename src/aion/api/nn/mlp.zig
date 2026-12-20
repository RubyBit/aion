// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const layer = @import("layer.zig");
const linear = @import("linear.zig");
const activation = @import("activation.zig");

const Builder = layer.Builder;
const TensorRef = layer.TensorRef;
const Error = layer.Error;
const Linear = linear.Linear;
const Kind = activation.Kind;

/// `fc2(act(fc1(x)))`, the plain two-matmul feed-forward block.
pub const FeedForward = struct {
    fc1: Linear,
    fc2: Linear,
    act: Kind = .silu,
    name: ?[]const u8 = null,

    pub fn forward(self: FeedForward, bld: *Builder, x: TensorRef) Error!TensorRef {
        const scope = try layer.enter(bld, self.name);
        defer layer.leave(bld, scope);
        const h = try layer.at(self.fc1, "fc1").forward(bld, x);
        return layer.at(self.fc2, "fc2").forward(bld, try bld.unary(self.act, h));
    }
};

/// `down_proj(act(gate_proj(x)) * up_proj(x))`: SwiGLU (`.silu`), GeGLU (`.gelu`).
///
/// The gate and up projections are separate, the way checkpoints ship them; the
/// compiler fuses the activation and multiply where a fused kernel applies.
pub const GatedMLP = struct {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    act: Kind = .silu,
    name: ?[]const u8 = null,

    pub fn forward(self: GatedMLP, bld: *Builder, x: TensorRef) Error!TensorRef {
        // Multiplied elementwise, so a width mismatch is a wiring error.
        if (try self.gate_proj.outFeatures() != try self.up_proj.outFeatures()) return Error.InvalidArgument;
        const scope = try layer.enter(bld, self.name);
        defer layer.leave(bld, scope);
        const g = try layer.at(self.gate_proj, "gate_proj").forward(bld, x);
        const u = try layer.at(self.up_proj, "up_proj").forward(bld, x);
        const gated = try bld.mul(try bld.unary(self.act, g), u);
        return layer.at(self.down_proj, "down_proj").forward(bld, gated);
    }
};

/// `a * sigmoid(b)`, `a` and `b` the halves of a projection's last axis: the GLU of
/// a Conformer convolution module.
pub const GLU = struct {
    proj: Linear,
    name: ?[]const u8 = null,

    pub fn forward(self: GLU, bld: *Builder, x: TensorRef) Error!TensorRef {
        const total = try self.proj.outFeatures();
        if (total == 0 or total % 2 != 0) return Error.InvalidArgument;
        const half = total / 2;
        const scope = try layer.enter(bld, self.name);
        defer layer.leave(bld, scope);
        const both = try layer.at(self.proj, "proj").forward(bld, x);
        const a = try layer.sliceLast(bld, both, 0, half);
        const g = try layer.sliceLast(bld, both, half, half);
        return bld.mul(try bld.unary(.sigmoid, g), a);
    }
};

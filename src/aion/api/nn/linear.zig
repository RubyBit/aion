// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const layer = @import("layer.zig");

const Builder = layer.Builder;
const TensorRef = layer.TensorRef;
const Tensor = layer.Tensor;
const DType = layer.DType;
const Error = layer.Error;

/// `y = alpha * x @ wᵀ (+ b)`, with `w` as `[out, in]`: the layout torch and GGUF
/// store, so a checkpoint's weight binds as it is. The compiler turns the transposed
/// read into a contraction against `w`'s rows; nothing is copied.
///
/// A tied output head is a `Linear` holding the embedding's table: one tensor is one
/// weight.
pub const Linear = struct {
    weight: Tensor,
    bias: ?Tensor = null,
    name: ?[]const u8 = null,
    /// Store the weight as this quantized type (`.q8_0`); the bias stays as it is.
    dtype: ?DType = null,
    /// Output scale, folded into the matmul.
    alpha: f32 = 1.0,

    pub fn forward(self: Linear, bld: *Builder, x: TensorRef) Error!TensorRef {
        const scope = try layer.enter(bld, self.name);
        defer layer.leave(bld, scope);
        const w = try layer.weight(bld, self.weight, "weight", self.dtype);
        const y = try bld.matmul(x, try bld.permute(w, &.{ 1, 0 }), self.alpha);
        const b = self.bias orelse return y;
        return bld.add(y, try layer.weight(bld, b, "bias", null));
    }

    /// The width it projects to: the rows of its `[out, in]` weight.
    pub fn outFeatures(self: Linear) Error!usize {
        if (self.weight.shape.len != 2) return Error.InvalidArgument;
        return self.weight.shape[0];
    }
};

/// Row lookup into a `[vocab, dim]` table: `out[.., t, :] = table[ids[.., t], :]`.
pub const Embedding = struct {
    weight: Tensor,
    name: ?[]const u8 = null,
    dtype: ?DType = null,

    /// `ids` is i32 `[.., seq]`; the output gains a trailing `dim` axis.
    pub fn forward(self: Embedding, bld: *Builder, ids: TensorRef) Error!TensorRef {
        if (self.weight.shape.len != 2) return Error.InvalidArgument;
        const scope = try layer.enter(bld, self.name);
        defer layer.leave(bld, scope);
        return bld.gather(try layer.weight(bld, self.weight, "weight", self.dtype), ids, 0, 0);
    }
};

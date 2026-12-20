// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const layer = @import("layer.zig");

const Builder = layer.Builder;
const TensorRef = layer.TensorRef;
const Tensor = layer.Tensor;
const Dim = layer.Dim;
const Error = layer.Error;

pub const LSTMState = struct {
    h: TensorRef,
    c: TensorRef,
};

/// Single-timestep LSTM cell, weights `weight_ih [input, 4h]`, `weight_hh [h, 4h]`
/// and, both or neither, biases `[4h]`. Inputs are `x [batch, input]` and
/// `h`, `c [batch, h]`.
///
/// The fused op returns a packed `[batch, 2h]` state; `forward` splits it, so callers
/// get `h` and `c` rather than re-deriving the offsets.
pub const LSTMCell = struct {
    weight_ih: Tensor,
    weight_hh: Tensor,
    bias_ih: ?Tensor = null,
    bias_hh: ?Tensor = null,
    name: ?[]const u8 = null,

    pub fn hiddenSize(self: LSTMCell) Error!usize {
        const ih = self.weight_ih.shape;
        const hh = self.weight_hh.shape;
        if (ih.len != 2 or hh.len != 2 or ih[1] == 0 or ih[1] % 4 != 0) return Error.InvalidArgument;
        const hidden = ih[1] / 4;
        if (hh[0] != hidden or hh[1] != ih[1]) return Error.InvalidArgument;
        if ((self.bias_ih == null) != (self.bias_hh == null)) return Error.InvalidArgument;
        return hidden;
    }

    pub fn forward(self: LSTMCell, bld: *Builder, x: TensorRef, h: TensorRef, c: TensorRef) Error!LSTMState {
        const hidden = try self.hiddenSize();
        const scope = try layer.enter(bld, self.name);
        defer layer.leave(bld, scope);
        const w_ih = try layer.weight(bld, self.weight_ih, "weight_ih", null);
        const w_hh = try layer.weight(bld, self.weight_hh, "weight_hh", null);
        const b_ih = if (self.bias_ih) |t| try layer.weight(bld, t, "bias_ih", null) else null;
        const b_hh = if (self.bias_hh) |t| try layer.weight(bld, t, "bias_hh", null) else null;
        const packed_state = try bld.lstmCell(x, h, c, w_ih, w_hh, b_ih, b_hh);

        // As authored, so a free batch axis stays free across the split.
        const batch = try bld.dimAt(packed_state, 0);
        const lens = [_]Dim{ batch, .{ .size = hidden } };
        return .{
            .h = try layer.slice(bld, packed_state, &.{ 0, 0 }, &lens),
            .c = try layer.slice(bld, packed_state, &.{ 0, hidden }, &lens),
        };
    }
};

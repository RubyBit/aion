// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const layer = @import("layer.zig");

const Builder = layer.Builder;
const TensorRef = layer.TensorRef;
const Tensor = layer.Tensor;
const DType = layer.DType;
const Error = layer.Error;

pub const LSTMState = struct {
    h: TensorRef,
    c: TensorRef,
};

/// Single-timestep LSTM cell, PyTorch's gates (input, forget, cell, output), weights
/// `weight_ih [input, 4h]`, `weight_hh [h, 4h]` and, both or neither, biases `[4h]`.
/// Inputs are `x [batch, input]` and `h`, `c [batch, h]`.
///
/// Built from matmuls and elementwise ops: there is no LSTM op.
pub const LSTMCell = struct {
    weight_ih: Tensor,
    weight_hh: Tensor,
    bias_ih: ?Tensor = null,
    bias_hh: ?Tensor = null,
    name: ?[]const u8 = null,
    /// Store both weights as this quantized type (`.q8_0`); the biases stay as they are.
    dtype: ?DType = null,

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
        const w_ih = try layer.weight(bld, self.weight_ih, "weight_ih", self.dtype);
        const w_hh = try layer.weight(bld, self.weight_hh, "weight_hh", self.dtype);
        const b_ih = if (self.bias_ih) |t| try layer.weight(bld, t, "bias_ih", null) else null;
        const b_hh = if (self.bias_hh) |t| try layer.weight(bld, t, "bias_hh", null) else null;
        var gates = try bld.add(try bld.matmul(x, w_ih, 1.0), try bld.matmul(h, w_hh, 1.0));
        if (b_ih) |bias| gates = try bld.add(gates, bias);
        if (b_hh) |bias| gates = try bld.add(gates, bias);
        const i = try bld.unary(.sigmoid, try layer.sliceLast(bld, gates, 0, hidden));
        const f = try bld.unary(.sigmoid, try layer.sliceLast(bld, gates, hidden, hidden));
        const g = try bld.unary(.tanh, try layer.sliceLast(bld, gates, 2 * hidden, hidden));
        const o = try bld.unary(.sigmoid, try layer.sliceLast(bld, gates, 3 * hidden, hidden));
        const c_t = try bld.add(try bld.mul(f, c), try bld.mul(i, g));
        return .{ .h = try bld.mul(o, try bld.unary(.tanh, c_t)), .c = c_t };
    }
};

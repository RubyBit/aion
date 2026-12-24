// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");
const layer = @import("layer.zig");
const types = @import("../../backend/types.zig");
const window = @import("../../graph/window.zig");

const Builder = layer.Builder;
const TensorRef = layer.TensorRef;
const Tensor = layer.Tensor;
const DType = layer.DType;
const Error = layer.Error;

pub const PadMode = types.PadMode;

/// NLC (channel-last) conv1d, weight `[k, c_in/groups, c_out]`.
pub const Conv1D = struct {
    weight: Tensor,
    bias: ?Tensor = null,
    name: ?[]const u8 = null,
    dtype: ?DType = null,
    stride: usize = 1,
    dilation: usize = 1,
    pad_left: usize = 0,
    pad_right: usize = 0,
    pad_mode: PadMode = .zero,
    groups: usize = 1,

    /// One filter per channel, weight `[k, 1, channels]`: `groups` is the channel
    /// count, read off the weight, so it cannot be set wrong.
    pub fn depthwise(conv: Conv1D) Error!Conv1D {
        const s = conv.weight.shape;
        if (s.len != 3 or s[1] != 1 or s[2] == 0) return Error.InvalidArgument;
        var out = conv;
        out.groups = s[2];
        return out;
    }

    /// Left-only padding of `(k - 1) * dilation`, so no output frame depends on a
    /// future input frame: what a streaming model needs.
    pub fn causal(conv: Conv1D) Error!Conv1D {
        const s = conv.weight.shape;
        if (s.len != 3 or s[0] == 0 or conv.dilation == 0) return Error.InvalidArgument;
        var out = conv;
        out.pad_left = std.math.mul(usize, s[0] - 1, conv.dilation) catch return Error.InvalidArgument;
        out.pad_right = 0;
        return out;
    }

    pub fn forward(self: Conv1D, bld: *Builder, x: TensorRef) Error!TensorRef {
        const scope = try layer.enter(bld, self.name);
        defer layer.leave(bld, scope);
        const b = if (self.bias) |t| try layer.weight(bld, t, "bias", null) else null;
        const w = try layer.weight(bld, self.weight, "weight", self.dtype);
        return bld.conv1dPadMode(x, w, b, self.stride, self.dilation, self.pad_left, self.pad_right, self.pad_mode, self.groups);
    }
};

/// NHWC conv2d, weight `[k_h, k_w, c_in/groups, c_out]`.
pub const Conv2D = struct {
    weight: Tensor,
    bias: ?Tensor = null,
    name: ?[]const u8 = null,
    dtype: ?DType = null,
    stride_h: usize = 1,
    stride_w: usize = 1,
    dilation_h: usize = 1,
    dilation_w: usize = 1,
    pad_top: usize = 0,
    pad_bottom: usize = 0,
    pad_left: usize = 0,
    pad_right: usize = 0,
    pad_mode: PadMode = .zero,
    groups: usize = 1,

    pub fn forward(self: Conv2D, bld: *Builder, x: TensorRef) Error!TensorRef {
        const scope = try layer.enter(bld, self.name);
        defer layer.leave(bld, scope);
        const b = if (self.bias) |t| try layer.weight(bld, t, "bias", null) else null;
        const w = try layer.weight(bld, self.weight, "weight", self.dtype);
        return bld.conv2dPadMode(
            x,
            w,
            b,
            self.stride_h,
            self.stride_w,
            self.dilation_h,
            self.dilation_w,
            self.pad_top,
            self.pad_bottom,
            self.pad_left,
            self.pad_right,
            self.pad_mode,
            self.groups,
        );
    }
};

/// NHWC pooling, by max unless `kind` says otherwise. It holds no weights, so it
/// adds no scope.
pub const Pool2D = struct {
    kind: window.PoolKind = .max,
    kernel_h: usize,
    kernel_w: usize,
    /// Null strides by the kernel size.
    stride_h: ?usize = null,
    stride_w: ?usize = null,
    dilation_h: usize = 1,
    dilation_w: usize = 1,
    pad_top: usize = 0,
    pad_bottom: usize = 0,
    pad_left: usize = 0,
    pad_right: usize = 0,
    ceil_mode: bool = false,

    pub fn forward(self: Pool2D, bld: *Builder, x: TensorRef) Error!TensorRef {
        return bld.pool2D(x, .{
            .kind = self.kind,
            .kernel_h = self.kernel_h,
            .kernel_w = self.kernel_w,
            .stride_h = self.stride_h orelse self.kernel_h,
            .stride_w = self.stride_w orelse self.kernel_w,
            .dilation_h = self.dilation_h,
            .dilation_w = self.dilation_w,
            .pad_top = self.pad_top,
            .pad_bottom = self.pad_bottom,
            .pad_left = self.pad_left,
            .pad_right = self.pad_right,
            .ceil_mode = self.ceil_mode,
        });
    }
};

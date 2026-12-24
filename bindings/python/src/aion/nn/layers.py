# SPDX-License-Identifier: Apache-2.0
"""Layer catalog, mirroring `src/aion/api/nn`.

Weight layouts: `Linear` is `[out, in]` (torch's and GGUF's), conv1d is
`[k, c_in/groups, c_out]` (NLC), conv2d is `[k_h, k_w, c_in/groups, c_out]`
(NHWC). Converting a foreign checkpoint's convolutions into that order is the
converter's job.

A weight argument is data or a `Parameter`. A `Parameter` is a weight's
identity, so passing one layer's `Parameter` to another ties them: one weight.
"""
from __future__ import annotations

from typing import Optional, Sequence, TypedDict

from ..builder import TensorRef
from ..dtype import float32
from ..types import DTypeLike
from .module import Module, WeightArg, as_parameter, builder_of, shape_of

# `matmul` aligns operand ranks itself, so a 2-D weight works against a
# `[batch, seq, in]` activation with no reshape here.


class Conv1DOpts(TypedDict):
    """Exactly `Builder.conv1d`'s keyword arguments, so `**opts` stays typed."""

    stride: int
    dilation: int
    pad_left: int
    pad_right: int
    pad_mode: str
    groups: int


class Conv1DPadding(TypedDict):
    """The subset `causal_pad` fixes; splat into a `Conv1D(...)` call."""

    dilation: int
    pad_left: int
    pad_right: int


class Conv2DOpts(TypedDict):
    """Exactly `Builder.conv2d`'s keyword arguments."""

    stride_h: int
    stride_w: int
    dilation_h: int
    dilation_w: int
    pad_top: int
    pad_bottom: int
    pad_left: int
    pad_right: int
    pad_mode: str
    groups: int


class Linear(Module):
    """`y = x @ w.T (+ b)`, with `w` as `[out, in]`: the layout torch and GGUF
    store, so a checkpoint's weight binds as it is. The compiler turns the
    transposed read into a contraction against `w`'s rows; nothing is copied.

    Pass ``dtype=aion.q8_0`` to quantize the weight in the core (bias stays float).
    """

    def __init__(
        self,
        weight: WeightArg,
        bias: Optional[WeightArg] = None,
        *,
        name: Optional[str] = None,
        dtype: DTypeLike = float32,
        alpha: float = 1.0,
    ) -> None:
        self._layer_name = name
        self.weight = as_parameter(weight, dtype=dtype)
        self.bias = as_parameter(bias, dtype=float32) if bias is not None else None
        self.alpha = float(alpha)

    def forward(self, x: TensorRef) -> TensorRef:
        b = builder_of(x)
        with self._scoped(b):
            w = self.weight.value(b, "weight")
            y = b.matmul(x, w.T, self.alpha)
            if self.bias is not None:
                y = b.add(y, self.bias.value(b, "bias"))
            return y


class Embedding(Module):
    """Row lookup into a `[vocab, dim]` table.

    A tied output head reads the same table: `nn.Linear(embed.weight)`, or, once
    the embedding ran, `embed.weight.binding(b)`, the table being `[vocab, dim]`
    like any `Linear` weight.
    """

    def __init__(
        self,
        table: WeightArg,
        *,
        name: Optional[str] = None,
        dtype: DTypeLike = float32,
    ) -> None:
        self._layer_name = name
        self.weight = as_parameter(table, dtype=dtype)

    def forward(self, ids: TensorRef) -> TensorRef:
        b = builder_of(ids)
        with self._scoped(b):
            return b.gather(self.weight.value(b, "weight"), ids, axis=0)


class _Norm(Module):
    """Shared body for LayerNorm/RMSNorm.

    `gamma`/`beta` are optional: an omitted one becomes the shared identity vector
    the Builder synthesizes (`ones`/`zeros`), so "RMSNorm with no bias" stops being
    the caller's problem even though the op takes both operands unconditionally.
    """

    _default_eps: float = 1e-5

    def __init__(
        self,
        gamma: Optional[WeightArg] = None,
        beta: Optional[WeightArg] = None,
        *,
        name: Optional[str] = None,
        eps: Optional[float] = None,
        normalized_shape: Optional[Sequence[int]] = None,
    ) -> None:
        self._layer_name = name
        if normalized_shape is not None:
            shape = tuple(int(d) for d in normalized_shape)
        elif gamma is not None:
            shape = _shape_of(gamma)
        else:
            raise ValueError(
                "normalized_shape is required when gamma is omitted: "
                "nothing else determines the normalized width"
            )
        self.normalized_shape = shape
        self.eps = float(eps) if eps is not None else self._default_eps
        self.weight = as_parameter(gamma, dtype=float32) if gamma is not None else None
        self.bias = as_parameter(beta, dtype=float32) if beta is not None else None

    @property
    def _width(self) -> int:
        n = 1
        for d in self.normalized_shape:
            n *= int(d)
        return n

    def forward(self, x: TensorRef) -> TensorRef:
        b = builder_of(x)
        with self._scoped(b):
            g = self.weight.value(b, "weight") if self.weight is not None else b.ones(self._width)
            bt = self.bias.value(b, "bias") if self.bias is not None else b.zeros(self._width)
            return self._apply(b, x, g, bt)

    def _apply(self, b, x: TensorRef, g: TensorRef, bt: TensorRef) -> TensorRef:  # pragma: no cover
        raise NotImplementedError


class LayerNorm(_Norm):
    """`(x - mean) / sqrt(var + eps) * gamma + beta` over the trailing dims."""

    _default_eps = 1e-5

    def _apply(self, b, x: TensorRef, g: TensorRef, bt: TensorRef) -> TensorRef:
        return b.layernorm(x, g, bt, eps=self.eps, normalized_shape=self.normalized_shape)


class RMSNorm(_Norm):
    """`x / sqrt(mean(x^2) + eps) * gamma + beta` over the trailing dims."""

    _default_eps = 1e-6

    def _apply(self, b, x: TensorRef, g: TensorRef, bt: TensorRef) -> TensorRef:
        return b.rmsnorm(x, g, bt, eps=self.eps, normalized_shape=self.normalized_shape)


class Conv1D(Module):
    """NLC (channel-last) conv1d, weight `[k, c_in/groups, c_out]`."""

    def __init__(
        self,
        weight: WeightArg,
        bias: Optional[WeightArg] = None,
        *,
        name: Optional[str] = None,
        dtype: DTypeLike = float32,
        stride: int = 1,
        dilation: int = 1,
        pad_left: int = 0,
        pad_right: int = 0,
        pad_mode: str = "zero",
        groups: int = 1,
    ) -> None:
        self._layer_name = name
        self.weight = as_parameter(weight, dtype=dtype)
        self.bias = as_parameter(bias, dtype=float32) if bias is not None else None
        self.opts: Conv1DOpts = {
            "stride": stride, "dilation": dilation, "pad_left": pad_left,
            "pad_right": pad_right, "pad_mode": pad_mode, "groups": groups,
        }

    def forward(self, x: TensorRef) -> TensorRef:
        b = builder_of(x)
        with self._scoped(b):
            bias = self.bias.value(b, "bias") if self.bias is not None else None
            return b.conv1d(x, self.weight.value(b, "weight"), bias, **self.opts)

    @staticmethod
    def causal_pad(kernel: int, dilation: int = 1) -> Conv1DPadding:
        """Left-only padding of `(k - 1) * dilation`.

        No output frame then depends on a future input frame, which is what a
        streaming model needs and a classic source of train/serve skew when off
        by one.
        """
        if kernel <= 0 or dilation <= 0:
            raise ValueError("kernel and dilation must be > 0")
        return {"dilation": dilation, "pad_left": (kernel - 1) * dilation, "pad_right": 0}


class DepthwiseConv1D(Conv1D):
    """Conv1D with one filter per channel, weight `[k, 1, channels]`.

    Groups are derived from the weight, so the "groups must equal the channel
    count" invariant cannot be set wrong.
    """

    def __init__(
        self,
        weight: WeightArg,
        bias: Optional[WeightArg] = None,
        *,
        name: Optional[str] = None,
        dtype: DTypeLike = float32,
        stride: int = 1,
        dilation: int = 1,
        pad_left: int = 0,
        pad_right: int = 0,
        pad_mode: str = "zero",
    ) -> None:
        shape = _shape_of(weight)
        if len(shape) != 3 or shape[1] != 1:
            raise ValueError(
                f"depthwise conv1d weight must be [k, 1, channels], got {shape}"
            )
        # `groups` is derived, never passed: that is the invariant this type exists
        # to enforce.
        super().__init__(
            weight, bias, name=name, dtype=dtype, stride=stride, dilation=dilation,
            pad_left=pad_left, pad_right=pad_right, pad_mode=pad_mode,
            groups=int(shape[2]),
        )


class _Pool2D(Module):
    def __init__(self, kernel_size: int | tuple[int, int], *,
                 stride: int | tuple[int, int] | None = None,
                 dilation: int | tuple[int, int] = 1,
                 padding: tuple[int, int, int, int] = (0, 0, 0, 0),
                 ceil_mode: bool = False):
        def pair(value):
            return (value, value) if isinstance(value, int) else value
        kernel = pair(kernel_size)
        stride = kernel if stride is None else pair(stride)
        dilation = pair(dilation)
        self.window = dict(
            kernel_h=kernel[0], kernel_w=kernel[1], stride_h=stride[0], stride_w=stride[1],
            dilation_h=dilation[0], dilation_w=dilation[1],
            pad_top=padding[0], pad_bottom=padding[1], pad_left=padding[2], pad_right=padding[3],
            ceil_mode=ceil_mode)


class MaxPool2D(_Pool2D):
    """NHWC max pooling; stride defaults to kernel size, padding is `(top, bottom, left, right)`."""

    def forward(self, x: TensorRef) -> TensorRef:
        return builder_of(x).max_pool2d(x, **self.window)


class AvgPool2D(_Pool2D):
    """NHWC average pooling, set up like `MaxPool2D`. Padding counts as zeros, or with
    `count_include_pad=False` not at all."""

    def __init__(self, kernel_size: int | tuple[int, int], *, count_include_pad: bool = True, **window):
        super().__init__(kernel_size, **window)
        self.count_include_pad = count_include_pad

    def forward(self, x: TensorRef) -> TensorRef:
        return builder_of(x).avg_pool2d(x, **self.window, count_include_pad=self.count_include_pad)


class Conv2D(Module):
    """NHWC conv2d, weight `[k_h, k_w, c_in/groups, c_out]`."""

    def __init__(
        self,
        weight: WeightArg,
        bias: Optional[WeightArg] = None,
        *,
        name: Optional[str] = None,
        dtype: DTypeLike = float32,
        stride_h: int = 1,
        stride_w: int = 1,
        dilation_h: int = 1,
        dilation_w: int = 1,
        pad_top: int = 0,
        pad_bottom: int = 0,
        pad_left: int = 0,
        pad_right: int = 0,
        pad_mode: str = "zero",
        groups: int = 1,
    ) -> None:
        self._layer_name = name
        self.weight = as_parameter(weight, dtype=dtype)
        self.bias = as_parameter(bias, dtype=float32) if bias is not None else None
        self.opts: Conv2DOpts = {
            "stride_h": stride_h, "stride_w": stride_w,
            "dilation_h": dilation_h, "dilation_w": dilation_w,
            "pad_top": pad_top, "pad_bottom": pad_bottom,
            "pad_left": pad_left, "pad_right": pad_right,
            "pad_mode": pad_mode, "groups": groups,
        }

    def forward(self, x: TensorRef) -> TensorRef:
        b = builder_of(x)
        with self._scoped(b):
            bias = self.bias.value(b, "bias") if self.bias is not None else None
            return b.conv2d(x, self.weight.value(b, "weight"), bias, **self.opts)


class LSTMCell(Module["tuple[TensorRef, TensorRef]"]):
    """Single-timestep LSTM cell, PyTorch's gates (input, forget, cell, output).

    Weights are Aion-native: `w_ih [input, 4h]`, `w_hh [h, 4h]`, biases `[4h]`.
    Built from matmuls and elementwise ops: there is no LSTM op.

    Pass ``dtype=aion.q8_0`` to quantize both weights in the core (biases stay float).
    """

    def __init__(
        self,
        w_ih: WeightArg,
        w_hh: WeightArg,
        b_ih: Optional[WeightArg] = None,
        b_hh: Optional[WeightArg] = None,
        *,
        name: Optional[str] = None,
        dtype: DTypeLike = float32,
    ) -> None:
        self._layer_name = name
        if (b_ih is None) != (b_hh is None):
            raise ValueError("LSTM biases come as a pair: provide both or neither")

        ih, hh = _shape_of(w_ih), _shape_of(w_hh)
        if len(ih) != 2 or len(hh) != 2:
            raise ValueError(f"LSTM weights must be rank-2, got {ih} and {hh}")
        gate_dim = int(ih[1])
        if gate_dim % 4 != 0:
            raise ValueError(f"LSTM gate dim must be a multiple of 4, got {gate_dim}")
        hidden = gate_dim // 4
        if hh != (hidden, gate_dim):
            raise ValueError(f"w_hh must be [{hidden}, {gate_dim}], got {hh}")

        self.input_size = int(ih[0])
        self.hidden_size = hidden
        self.weight_ih = as_parameter(w_ih, dtype=dtype)
        self.weight_hh = as_parameter(w_hh, dtype=dtype)
        self.bias_ih = as_parameter(b_ih, dtype=float32) if b_ih is not None else None
        self.bias_hh = as_parameter(b_hh, dtype=float32) if b_hh is not None else None

    def forward(self, x: TensorRef, h: TensorRef, c: TensorRef) -> tuple[TensorRef, TensorRef]:
        b = builder_of(x)
        with self._scoped(b):
            w_ih = self.weight_ih.value(b, "weight_ih")
            w_hh = self.weight_hh.value(b, "weight_hh")
            biases = None
            if self.bias_ih is not None and self.bias_hh is not None:
                biases = (self.bias_ih.value(b, "bias_ih"), self.bias_hh.value(b, "bias_hh"))
            gates = b.matmul(x, w_ih) + b.matmul(h, w_hh)
            if biases is not None:
                gates = gates + biases[0] + biases[1]
            hh = self.hidden_size
            i = b.slice_last_dim(gates, 0, hh).sigmoid()
            f = b.slice_last_dim(gates, hh, hh).sigmoid()
            g = b.slice_last_dim(gates, 2 * hh, hh).tanh()
            o = b.slice_last_dim(gates, 3 * hh, hh).sigmoid()
            c_t = f * c + i * g
            return o * c_t.tanh(), c_t


class Activation(Module):
    """A stateless activation, so it composes inside `Sequential`.

    Deliberately opens no scope: it adds no parameters and one op, so a level
    here would only deepen every path.
    """

    def __init__(self, kind: str) -> None:
        self.kind = kind

    def forward(self, x: TensorRef) -> TensorRef:
        return builder_of(x).unary(self.kind, x)


_shape_of = shape_of

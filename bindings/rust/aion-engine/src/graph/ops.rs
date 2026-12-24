// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

use super::{Builder, Dim, Value};
use crate::tensor::DType;
use aion_engine_sys as sys;
use std::ops::{Add, Div, Mul, Neg, Sub};

use sys::AionBinaryOp as Bin;
use sys::AionOp as Op;
use sys::AionUnaryOp as Un;

/// Keys a query attends to: `[anchor - left, anchor + span + right)`, where
/// `anchor` is the query (its chunk's start when `chunk` is set) and `span` is
/// `chunk` or 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Window {
    pub left: u32,
    pub right: u32,
    pub chunk: u32,
}

impl Window {
    /// No limit on a side.
    pub const UNBOUNDED: u32 = u32::MAX;
    /// Every key.
    pub const FULL: Window = Window { left: Window::UNBOUNDED, right: Window::UNBOUNDED, chunk: 0 };
    /// Every key up to the query's own.
    pub const CAUSAL: Window = Window { left: Window::UNBOUNDED, right: 0, chunk: 0 };

    /// `left` keys before the query and `right` after it, the query included.
    pub const fn sliding(left: u32, right: u32) -> Window {
        Window { left, right, chunk: 0 }
    }

    /// Every query in a chunk of `size` sees that chunk and `left` keys before it.
    pub const fn chunked(size: u32, left: u32) -> Window {
        Window { left, right: 0, chunk: size }
    }

    fn to_c(self) -> sys::AionAttentionWindow {
        sys::AionAttentionWindow { left: self.left, right: self.right, chunk: self.chunk }
    }
}

/// Attention's settings; [`Attention::new`] fills in the rest.
#[derive(Debug, Clone, Copy)]
pub struct Attention<'b> {
    /// Applied to the logits; usually `1 / sqrt(head_dim)`.
    pub scale: f32,
    pub window: Window,
    /// Caps logits at `cap * tanh(logit / cap)`; 0 leaves them alone.
    pub logit_soft_cap: f32,
    /// i32 `[batch, query]` absolute positions; default: query `l` is at
    /// `keys - queries + l`, the row itself when the two match and the tail when a
    /// chunk attends over cached history.
    pub query_positions: Option<Value<'b>>,
    /// i32 `[batch]` keys visible per batch; default: all of them.
    pub kv_lengths: Option<Value<'b>>,
    /// f32 `[batch, heads, query, P]` relative terms, added to `q·k` before the
    /// scale at offset `rel_zero_index + key - query`; an offset outside `[0, P)`
    /// adds nothing. Transformer-XL's `(q + v)·posᵀ` is one.
    pub rel: Option<Value<'b>>,
    pub rel_zero_index: usize,
    /// f32 `[1|batch, 1|heads, query, key]`, added after the soft cap: what a
    /// window cannot express, such as padding.
    pub bias: Option<Value<'b>>,
}

impl Attention<'_> {
    /// Causal attention scaled by `scale`.
    pub fn new(scale: f32) -> Self {
        Attention {
            scale,
            window: Window::CAUSAL,
            logit_soft_cap: 0.0,
            query_positions: None,
            kv_lengths: None,
            rel: None,
            rel_zero_index: 0,
            bias: None,
        }
    }
}

/// How a convolution pads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PadMode {
    #[default]
    Zero,
    Reflect,
}

impl PadMode {
    fn to_c(self) -> sys::AionPadMode {
        match self {
            PadMode::Zero => sys::AionPadMode::AION_PAD_ZERO,
            PadMode::Reflect => sys::AionPadMode::AION_PAD_REFLECT,
        }
    }
}

/// A 1-D convolution's settings. Default: stride, dilation and groups 1, no
/// padding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Conv1d {
    pub stride: usize,
    pub dilation: usize,
    pub pad_left: usize,
    pub pad_right: usize,
    pub groups: usize,
    pub pad_mode: PadMode,
}

impl Default for Conv1d {
    fn default() -> Conv1d {
        Conv1d { stride: 1, dilation: 1, pad_left: 0, pad_right: 0, groups: 1, pad_mode: PadMode::Zero }
    }
}

/// A 2-D convolution's settings, NHWC. Default: strides, dilations and groups
/// 1, no padding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Conv2d {
    pub stride: (usize, usize),
    pub dilation: (usize, usize),
    /// Top, bottom.
    pub pad_h: (usize, usize),
    /// Left, right.
    pub pad_w: (usize, usize),
    pub groups: usize,
    pub pad_mode: PadMode,
}

impl Default for Conv2d {
    fn default() -> Conv2d {
        Conv2d { stride: (1, 1), dilation: (1, 1), pad_h: (0, 0), pad_w: (0, 0), groups: 1, pad_mode: PadMode::Zero }
    }
}

/// What a pooling window becomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PoolKind {
    /// The largest element. Padding is negative infinity; NaNs propagate.
    Max,
    /// The mean, with padding counted as zeros.
    Avg,
    /// The mean of the elements inside the input alone.
    AvgUnpadded,
}

/// 2-D pooling, NHWC.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pool2d {
    pub kind: PoolKind,
    /// Height, width.
    pub kernel: (usize, usize),
    pub stride: (usize, usize),
    pub dilation: (usize, usize),
    /// Top, bottom.
    pub pad_h: (usize, usize),
    /// Left, right.
    pub pad_w: (usize, usize),
    /// Round the output size up rather than down.
    pub ceil_mode: bool,
}

impl Pool2d {
    /// A `height` × `width` kernel, stride and dilation 1, no padding.
    pub fn new(kind: PoolKind, height: usize, width: usize) -> Pool2d {
        Pool2d {
            kind,
            kernel: (height, width),
            stride: (1, 1),
            dilation: (1, 1),
            pad_h: (0, 0),
            pad_w: (0, 0),
            ceil_mode: false,
        }
    }
}

/// Rotary position embedding's settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rope {
    pub base_frequency: f32,
    pub scale_factor: f32,
    /// The share of each head's dims that rotate.
    pub proportion: f32,
}

impl Rope {
    pub fn new(base_frequency: f32) -> Rope {
        Rope { base_frequency, scale_factor: 1.0, proportion: 1.0 }
    }
}

/// A short-time Fourier transform's settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Stft {
    pub n_fft: usize,
    pub hop_length: usize,
    /// Pad the signal so frame `t` is centred at `t * hop_length`.
    pub center: bool,
}

fn attr() -> sys::AionOpAttr {
    // SAFETY: a union of plain C structs, for which all zeros is valid.
    unsafe { std::mem::zeroed() }
}

impl Builder {
    fn op<'b>(&'b self, op: Op, inputs: &[Value<'b>], attr: sys::AionOpAttr) -> Value<'b> {
        let Some(ids) = self.id_list(inputs) else { return self.dead() };
        let spec = sys::AionOpSpec { op, inputs: ids.as_ptr(), inputs_len: ids.len(), attr };
        // SAFETY: a live builder; `spec` holds `ids.len()` ids and an attribute
        // whose pointers, if any, live for the call.
        self.value(|b, out| unsafe { sys::aion_builder_op(b, &spec, out) })
    }

    /// `values` joined along `axis`.
    pub fn concat<'b>(&'b self, values: &[Value<'b>], axis: i32) -> Value<'b> {
        let mut a = attr();
        a.concat.axis = axis;
        self.op(Op::AION_OP_CONCAT, values, a)
    }
}

impl<'b> Value<'b> {
    fn unary(self, op: Un) -> Value<'b> {
        let mut a = attr();
        a.unary.op = op;
        self.b.op(Op::AION_OP_UNARY, &[self], a)
    }

    fn binary(self, op: Bin, other: Value<'b>) -> Value<'b> {
        let mut a = attr();
        a.elemwise.op = op;
        self.b.op(Op::AION_OP_ELEMWISE, &[self, other], a)
    }

    fn axis_op(self, op: Op, axis: i32) -> Value<'b> {
        let mut a = attr();
        match op {
            Op::AION_OP_SOFTMAX => a.softmax.axis = axis,
            Op::AION_OP_UNSQUEEZE => a.unsqueeze.axis = axis,
            // `dim` and `iota` carry their axis in `argmax`'s member.
            _ => a.argmax.axis = axis,
        }
        self.b.op(op, &[self], a)
    }

    /// `self @ w`, over the last axis of `self` and the first of `w`; leading
    /// axes broadcast.
    pub fn matmul(self, w: Value<'b>) -> Value<'b> {
        self.matmul_scaled(w, 1.0)
    }

    /// `alpha * (self @ w)`, the scale folded into the matmul.
    pub fn matmul_scaled(self, w: Value<'b>, alpha: f32) -> Value<'b> {
        let mut a = attr();
        a.matmul.alpha = alpha;
        self.b.op(Op::AION_OP_MATMUL, &[self, w], a)
    }

    pub fn relu(self) -> Value<'b> {
        self.unary(Un::AION_UNARY_RELU)
    }

    pub fn gelu(self) -> Value<'b> {
        self.unary(Un::AION_UNARY_GELU)
    }

    pub fn silu(self) -> Value<'b> {
        self.unary(Un::AION_UNARY_SILU)
    }

    pub fn sigmoid(self) -> Value<'b> {
        self.unary(Un::AION_UNARY_SIGMOID)
    }

    pub fn tanh(self) -> Value<'b> {
        self.unary(Un::AION_UNARY_TANH)
    }

    pub fn sqrt(self) -> Value<'b> {
        self.unary(Un::AION_UNARY_SQRT)
    }

    pub fn ln(self) -> Value<'b> {
        self.unary(Un::AION_UNARY_LOG)
    }

    pub fn exp(self) -> Value<'b> {
        self.unary(Un::AION_UNARY_EXP)
    }

    pub fn abs(self) -> Value<'b> {
        self.unary(Un::AION_UNARY_ABS)
    }

    pub fn sin(self) -> Value<'b> {
        self.unary(Un::AION_UNARY_SIN)
    }

    pub fn cos(self) -> Value<'b> {
        self.unary(Un::AION_UNARY_COS)
    }

    /// To the nearest integer, halves to the even one.
    pub fn round(self) -> Value<'b> {
        self.unary(Un::AION_UNARY_ROUND)
    }

    pub fn floor(self) -> Value<'b> {
        self.unary(Un::AION_UNARY_FLOOR)
    }

    /// The larger of `self` and `other`, element by element; operands broadcast.
    pub fn maximum(self, other: Value<'b>) -> Value<'b> {
        self.binary(Bin::AION_BINARY_MAX, other)
    }

    /// The smaller of `self` and `other`, element by element; operands broadcast.
    pub fn minimum(self, other: Value<'b>) -> Value<'b> {
        self.binary(Bin::AION_BINARY_MIN, other)
    }

    /// `on_true` where `self` (i32) is nonzero, else `on_false`; all three
    /// broadcast. A comparison gives such a condition.
    pub fn select(self, on_true: Value<'b>, on_false: Value<'b>) -> Value<'b> {
        self.b.op(Op::AION_OP_WHERE, &[self, on_true, on_false], attr())
    }

    /// 1 where `self == other`, 0 elsewhere, as i32. Comparisons take two float
    /// or two i32 values; operands broadcast.
    pub fn equal(self, other: Value<'b>) -> Value<'b> {
        self.binary(Bin::AION_BINARY_EQ, other)
    }

    pub fn not_equal(self, other: Value<'b>) -> Value<'b> {
        self.binary(Bin::AION_BINARY_NE, other)
    }

    pub fn less(self, other: Value<'b>) -> Value<'b> {
        self.binary(Bin::AION_BINARY_LT, other)
    }

    pub fn less_equal(self, other: Value<'b>) -> Value<'b> {
        self.binary(Bin::AION_BINARY_LE, other)
    }

    pub fn greater(self, other: Value<'b>) -> Value<'b> {
        self.binary(Bin::AION_BINARY_GT, other)
    }

    pub fn greater_equal(self, other: Value<'b>) -> Value<'b> {
        self.binary(Bin::AION_BINARY_GE, other)
    }

    pub fn softmax(self, axis: i32) -> Value<'b> {
        self.axis_op(Op::AION_OP_SOFTMAX, axis)
    }

    /// Layer norm over the trailing `normalized_shape`: `gamma * norm(self) + beta`.
    pub fn layer_norm(self, gamma: Value<'b>, beta: Value<'b>, eps: f32, normalized_shape: &[usize]) -> Value<'b> {
        self.norm(Op::AION_OP_LAYERNORM, gamma, beta, eps, normalized_shape)
    }

    /// RMS norm over the trailing `normalized_shape`: `gamma * norm(self) + beta`.
    /// [`Builder::zeros`] is the identity `beta`.
    pub fn rms_norm(self, gamma: Value<'b>, beta: Value<'b>, eps: f32, normalized_shape: &[usize]) -> Value<'b> {
        self.norm(Op::AION_OP_RMSNORM, gamma, beta, eps, normalized_shape)
    }

    fn norm(self, op: Op, gamma: Value<'b>, beta: Value<'b>, eps: f32, normalized_shape: &[usize]) -> Value<'b> {
        let mut a = attr();
        a.norm.eps = eps;
        a.norm.normalized_shape = normalized_shape.as_ptr();
        a.norm.normalized_shape_len = normalized_shape.len();
        self.b.op(op, &[self, gamma, beta], a)
    }

    /// Grouped-query attention, time-major: `self` (the queries) is
    /// `[batch, query, heads, key_dim]`, `k` and `v` are
    /// `[batch, key, kv_heads, key/value_dim]`.
    pub fn attention(self, k: Value<'b>, v: Value<'b>, opts: Attention<'b>) -> Value<'b> {
        let mut a = attr();
        a.attention.scale = opts.scale;
        a.attention.window = opts.window.to_c();
        a.attention.attn_logits_soft_cap = opts.logit_soft_cap;
        a.attention.has_query_positions = opts.query_positions.is_some().into();
        a.attention.has_kv_lengths = opts.kv_lengths.is_some().into();
        a.attention.has_rel = opts.rel.is_some().into();
        a.attention.has_bias = opts.bias.is_some().into();
        a.attention.rel_zero_index = opts.rel_zero_index;
        let inputs: Vec<Value<'b>> =
            [Some(self), Some(k), Some(v), opts.query_positions, opts.kv_lengths, opts.rel, opts.bias]
                .into_iter()
                .flatten()
                .collect();
        self.b.op(Op::AION_OP_ATTENTION, &inputs, a)
    }

    /// Rotate `self` by `positions` (i32).
    pub fn rope(self, positions: Value<'b>, opts: Rope) -> Value<'b> {
        let mut a = attr();
        a.rope1d.base_frequency = opts.base_frequency;
        a.rope1d.scale_factor = opts.scale_factor;
        a.rope1d.rope_proportion = opts.proportion;
        self.b.op(Op::AION_OP_ROPE1D, &[self, positions], a)
    }

    pub fn conv1d(self, w: Value<'b>, bias: Option<Value<'b>>, opts: Conv1d) -> Value<'b> {
        let mut a = attr();
        a.conv1d.stride = opts.stride;
        a.conv1d.dilation = opts.dilation;
        a.conv1d.pad_left = opts.pad_left;
        a.conv1d.pad_right = opts.pad_right;
        a.conv1d.groups = opts.groups;
        a.conv1d.pad_mode = opts.pad_mode.to_c();
        let inputs: Vec<Value<'b>> = [Some(self), Some(w), bias].into_iter().flatten().collect();
        self.b.op(Op::AION_OP_CONV1D, &inputs, a)
    }

    pub fn conv2d(self, w: Value<'b>, bias: Option<Value<'b>>, opts: Conv2d) -> Value<'b> {
        let mut a = attr();
        a.conv2d.stride_h = opts.stride.0;
        a.conv2d.stride_w = opts.stride.1;
        a.conv2d.dilation_h = opts.dilation.0;
        a.conv2d.dilation_w = opts.dilation.1;
        a.conv2d.pad_top = opts.pad_h.0;
        a.conv2d.pad_bottom = opts.pad_h.1;
        a.conv2d.pad_left = opts.pad_w.0;
        a.conv2d.pad_right = opts.pad_w.1;
        a.conv2d.groups = opts.groups;
        a.conv2d.pad_mode = opts.pad_mode.to_c();
        let inputs: Vec<Value<'b>> = [Some(self), Some(w), bias].into_iter().flatten().collect();
        self.b.op(Op::AION_OP_CONV2D, &inputs, a)
    }

    pub fn pool2d(self, opts: Pool2d) -> Value<'b> {
        let mut a = attr();
        a.pool2d.kind = match opts.kind {
            PoolKind::Max => sys::AionPoolKind::AION_POOL_MAX,
            PoolKind::Avg => sys::AionPoolKind::AION_POOL_AVG,
            PoolKind::AvgUnpadded => sys::AionPoolKind::AION_POOL_AVG_UNPADDED,
        };
        a.pool2d.kernel_h = opts.kernel.0;
        a.pool2d.kernel_w = opts.kernel.1;
        a.pool2d.stride_h = opts.stride.0;
        a.pool2d.stride_w = opts.stride.1;
        a.pool2d.dilation_h = opts.dilation.0;
        a.pool2d.dilation_w = opts.dilation.1;
        a.pool2d.pad_top = opts.pad_h.0;
        a.pool2d.pad_bottom = opts.pad_h.1;
        a.pool2d.pad_left = opts.pad_w.0;
        a.pool2d.pad_right = opts.pad_w.1;
        a.pool2d.ceil_mode = opts.ceil_mode.into();
        self.b.op(Op::AION_OP_POOL2D, &[self], a)
    }

    /// The STFT of `self` under `window`.
    pub fn stft(self, window: Value<'b>, opts: Stft) -> Value<'b> {
        let mut a = attr();
        a.stft.n_fft = opts.n_fft;
        a.stft.hop_length = opts.hop_length;
        a.stft.center = opts.center.into();
        self.b.op(Op::AION_OP_STFT, &[self, window], a)
    }

    pub fn rfft(self) -> Value<'b> {
        self.b.op(Op::AION_OP_RFFT, &[self], attr())
    }

    fn reduce(self, op: sys::AionReduceOp, axis: Option<i32>) -> Value<'b> {
        let mut a = attr();
        a.reduce.op = op;
        a.reduce.axis = axis.unwrap_or(0);
        a.reduce.has_axis = axis.is_some().into();
        self.b.op(Op::AION_OP_REDUCE, &[self], a)
    }

    pub fn sum(self, axis: i32) -> Value<'b> {
        self.reduce(sys::AionReduceOp::AION_REDUCE_SUM, Some(axis))
    }

    /// The sum of every element.
    pub fn sum_all(self) -> Value<'b> {
        self.reduce(sys::AionReduceOp::AION_REDUCE_SUM, None)
    }

    pub fn mean(self, axis: i32) -> Value<'b> {
        self.reduce(sys::AionReduceOp::AION_REDUCE_MEAN, Some(axis))
    }

    /// The mean of every element.
    pub fn mean_all(self) -> Value<'b> {
        self.reduce(sys::AionReduceOp::AION_REDUCE_MEAN, None)
    }

    pub fn max(self, axis: i32) -> Value<'b> {
        self.reduce(sys::AionReduceOp::AION_REDUCE_MAX, Some(axis))
    }

    /// The largest element.
    pub fn max_all(self) -> Value<'b> {
        self.reduce(sys::AionReduceOp::AION_REDUCE_MAX, None)
    }

    pub fn min(self, axis: i32) -> Value<'b> {
        self.reduce(sys::AionReduceOp::AION_REDUCE_MIN, Some(axis))
    }

    /// The smallest element.
    pub fn min_all(self) -> Value<'b> {
        self.reduce(sys::AionReduceOp::AION_REDUCE_MIN, None)
    }

    /// The same elements in `shape`. An axis given as a symbol stays dynamic.
    pub fn reshape<D: Into<Dim>>(self, shape: impl IntoIterator<Item = D>) -> Value<'b> {
        let Some(dims) = self.b.view_dims("reshape", shape.into_iter().map(Into::into).collect()) else {
            return self.b.dead();
        };
        let mut a = attr();
        a.reshape.shape = dims.sizes.as_ptr();
        a.reshape.shape_len = dims.sizes.len();
        a.reshape.shape_symbols = dims.symbols();
        self.b.op(Op::AION_OP_RESHAPE, &[self], a)
    }

    /// `lens[i]` elements from `starts[i]` along each axis. A length given as a
    /// symbol stays dynamic.
    pub fn slice<D: Into<Dim>>(self, starts: &[usize], lens: impl IntoIterator<Item = D>) -> Value<'b> {
        let Some(dims) = self.b.view_dims("slice", lens.into_iter().map(Into::into).collect()) else {
            return self.b.dead();
        };
        if dims.sizes.len() != starts.len() {
            self.b.fail(crate::Error::invalid(
                "slice",
                format!("{} starts but {} lengths", starts.len(), dims.sizes.len()),
            ));
            return self.b.dead();
        }
        let mut a = attr();
        a.slice.starts = starts.as_ptr();
        a.slice.lens = dims.sizes.as_ptr();
        a.slice.len = starts.len();
        a.slice.len_symbols = dims.symbols();
        self.b.op(Op::AION_OP_SLICE, &[self], a)
    }

    /// `len` elements from `start` along the last axis, every other axis
    /// whole: how a fused projection (QKV, gate and up) splits.
    pub fn slice_last(self, start: usize, len: usize) -> Value<'b> {
        let Ok(mut dims) = self.dims() else { return self.b.dead() };
        let Some(last) = dims.last_mut() else {
            self.b.fail(crate::Error::invalid("slice_last", "a value of rank 0"));
            return self.b.dead();
        };
        *last = Dim::Fixed(len);
        let mut starts = vec![0; dims.len()];
        *starts.last_mut().unwrap_or(&mut 0) = start;
        self.slice(&starts, dims)
    }

    /// Drop the size-1 `axis`.
    pub fn squeeze(self, axis: i32) -> Value<'b> {
        let mut a = attr();
        a.squeeze.axis = axis;
        a.squeeze.has_axis = 1;
        self.b.op(Op::AION_OP_SQUEEZE, &[self], a)
    }

    /// Drop every size-1 axis.
    pub fn squeeze_all(self) -> Value<'b> {
        self.b.op(Op::AION_OP_SQUEEZE, &[self], attr())
    }

    /// Insert a size-1 axis at `axis`.
    pub fn unsqueeze(self, axis: i32) -> Value<'b> {
        self.axis_op(Op::AION_OP_UNSQUEEZE, axis)
    }

    /// Output axis `i` is this value's axis `perm[i]`.
    pub fn permute(self, perm: &[usize]) -> Value<'b> {
        let mut a = attr();
        a.permute.perm = perm.as_ptr();
        a.permute.len = perm.len();
        self.b.op(Op::AION_OP_PERMUTE, &[self], a)
    }

    /// Axes `dim0` and `dim1` swapped (negative counts from the end), as PyTorch's:
    /// the `permute` that does it.
    pub fn transpose(self, dim0: i32, dim1: i32) -> Value<'b> {
        let Ok(rank) = self.dims().map(|d| d.len()) else { return self.b.dead() };
        let index = |axis: i32| {
            let a = if axis < 0 { axis + rank as i32 } else { axis };
            (0..rank as i32).contains(&a).then_some(a as usize)
        };
        let (Some(d0), Some(d1)) = (index(dim0), index(dim1)) else {
            self.b.fail(crate::Error::invalid(
                "transpose",
                format!("axes ({dim0}, {dim1}) are out of range for rank {rank}"),
            ));
            return self.b.dead();
        };
        let mut perm: Vec<usize> = (0..rank).collect();
        perm.swap(d0, d1);
        self.permute(&perm)
    }

    /// Grown by `before[i]` and `after[i]` elements along axis `i`: zeros, or
    /// reflected at the edge as NumPy's and PyTorch's (each below the axis size).
    pub fn pad(self, before: &[usize], after: &[usize], mode: PadMode) -> Value<'b> {
        if before.len() != after.len() {
            self.b.fail(crate::Error::invalid("pad", format!("{} before but {} after", before.len(), after.len())));
            return self.b.dead();
        }
        let mut a = attr();
        a.pad.before = before.as_ptr();
        a.pad.after = after.as_ptr();
        a.pad.len = before.len();
        a.pad.mode = mode.to_c();
        self.b.op(Op::AION_OP_PAD, &[self], a)
    }

    pub fn cast(self, dtype: DType) -> Value<'b> {
        let mut a = attr();
        a.cast.to_dtype = dtype.to_c();
        self.b.op(Op::AION_OP_CAST, &[self], a)
    }

    /// The i32 index of the largest element along `axis`.
    pub fn argmax(self, axis: i32) -> Value<'b> {
        self.axis_op(Op::AION_OP_ARGMAX, axis)
    }

    /// The `k` largest elements along `axis` and their i32 indices, best first,
    /// ties to the lowest index.
    pub fn topk(self, k: usize, axis: i32) -> (Value<'b>, Value<'b>) {
        self.top(k, axis, true)
    }

    /// The `k` smallest elements along `axis` and their i32 indices.
    pub fn topk_smallest(self, k: usize, axis: i32) -> (Value<'b>, Value<'b>) {
        self.top(k, axis, false)
    }

    fn top(self, k: usize, axis: i32, largest: bool) -> (Value<'b>, Value<'b>) {
        let b = self.b;
        let Some([x]) = b.ids([self]) else { return (b.dead(), b.dead()) };
        let mut indices = 0;
        // SAFETY: a live builder; valid out-parameters.
        let values =
            b.value(|p, out| unsafe { sys::aion_builder_topk(p, x, k, axis, largest.into(), out, &mut indices) });
        if values.id == super::DEAD { (b.dead(), b.dead()) } else { (values, Value { b, id: indices }) }
    }

    /// Slices of `self` along `axis` at the i32 `indices`, sharing the first
    /// `batch_dims` axes: an embedding lookup is `gather(ids, 0, 0)`.
    pub fn gather(self, indices: Value<'b>, axis: i32, batch_dims: usize) -> Value<'b> {
        let mut a = attr();
        a.gather.axis = axis;
        a.gather.batch_dims = batch_dims;
        self.b.op(Op::AION_OP_GATHER, &[self, indices], a)
    }

    /// `self` with `updates` written where [`gather`](Value::gather) with the same
    /// arguments reads. `updates` has that gather's shape, and may leave out axes of
    /// length one. Which of two updates to one place wins is unspecified.
    pub fn scatter(self, indices: Value<'b>, updates: Value<'b>, axis: i32, batch_dims: usize) -> Value<'b> {
        let mut a = attr();
        a.gather.axis = axis;
        a.gather.batch_dims = batch_dims;
        self.b.op(Op::AION_OP_SCATTER, &[self, indices, updates], a)
    }

    /// The cache `self`, `[batch, time, heads, dim]`, with `new`
    /// (`[batch, tokens, heads, dim]`) written at `end_index` (i32 `[batch]`).
    pub fn sequence_append(self, new: Value<'b>, end_index: Value<'b>) -> Value<'b> {
        self.b.op(Op::AION_OP_SEQUENCE_APPEND, &[self, new, end_index], attr())
    }

    /// The size of `axis` at run time, as an i32 `[1]`.
    pub fn dim_size(self, axis: i32) -> Value<'b> {
        self.axis_op(Op::AION_OP_DIM, axis)
    }

    /// i32 coordinates in `self`'s shape, counting up along `axis`.
    pub fn iota(self, axis: i32) -> Value<'b> {
        self.axis_op(Op::AION_OP_IOTA, axis)
    }

    /// A copy of `self` as a value of its own (an output distinct from an input).
    pub fn copy(self) -> Value<'b> {
        self.b.op(Op::AION_OP_COPY, &[self], attr())
    }
}

// A plain f32 on either side of an operator is a `Builder::constant`, so it
// goes with f32 values.
macro_rules! arith {
    ($trait:ident, $method:ident, $op:ident) => {
        impl<'b> $trait for Value<'b> {
            type Output = Value<'b>;
            fn $method(self, rhs: Value<'b>) -> Value<'b> {
                self.binary(Bin::$op, rhs)
            }
        }

        impl<'b> $trait<f32> for Value<'b> {
            type Output = Value<'b>;
            fn $method(self, rhs: f32) -> Value<'b> {
                self.binary(Bin::$op, self.b.constant(rhs))
            }
        }

        impl<'b> $trait<Value<'b>> for f32 {
            type Output = Value<'b>;
            fn $method(self, rhs: Value<'b>) -> Value<'b> {
                rhs.b.constant(self).binary(Bin::$op, rhs)
            }
        }
    };
}

arith!(Add, add, AION_BINARY_ADD);
arith!(Sub, sub, AION_BINARY_SUB);
arith!(Mul, mul, AION_BINARY_MUL);
arith!(Div, div, AION_BINARY_DIV);

impl<'b> Neg for Value<'b> {
    type Output = Value<'b>;
    fn neg(self) -> Value<'b> {
        self * -1.0
    }
}

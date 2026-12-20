// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

//! Weight layouts: [`Linear`] is `[out, in]` (torch's and GGUF's), a 1-D
//! convolution `[k, c_in / groups, c_out]` (NLC), a 2-D one
//! `[k_h, k_w, c_in / groups, c_out]` (NHWC). Putting a checkpoint's
//! convolutions in that order is the converter's job.

use super::{Layer, named, scoped};
use crate::Error;
use crate::graph::{self, Value, Weight};

/// `y = alpha * x @ wᵀ (+ bias)`, with `w` as `[out, in]`: the layout torch and
/// GGUF store, so a checkpoint's weight binds as it is. The transposed read is
/// a contraction against `w`'s rows; nothing is copied.
///
/// Quantize the weight with [`Weight::stored_as`]; the bias stays as it is.
#[derive(Debug, Clone)]
pub struct Linear {
    pub weight: Weight,
    pub bias: Option<Weight>,
    /// Output scale, folded into the matmul.
    pub alpha: f32,
    pub name: Option<String>,
}

impl Linear {
    pub fn new(weight: Weight) -> Linear {
        Linear { weight, bias: None, alpha: 1.0, name: None }
    }

    pub fn with_bias(mut self, bias: Weight) -> Linear {
        self.bias = Some(bias);
        self
    }

    pub fn alpha(mut self, alpha: f32) -> Linear {
        self.alpha = alpha;
        self
    }

    /// The width it projects to: the rows of its `[out, in]` weight.
    pub fn out_features(&self) -> Option<usize> {
        match self.weight.shape()[..] {
            [out, _] => Some(out),
            _ => None,
        }
    }
}

impl Layer for Linear {
    fn forward<'b>(&self, x: Value<'b>) -> Value<'b> {
        let b = x.builder();
        scoped(b, self.name(), || {
            let w = b.param("weight", self.weight.clone());
            let y = x.matmul_scaled(w.permute(&[1, 0]), self.alpha);
            match &self.bias {
                Some(bias) => y + b.param("bias", bias.clone()),
                None => y,
            }
        })
    }

    fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }
}

/// Row lookup into a `[vocab, dim]` table. A tied output head is a [`Linear`]
/// given the same `Weight`: one table.
#[derive(Debug, Clone)]
pub struct Embedding {
    pub weight: Weight,
    pub name: Option<String>,
}

impl Embedding {
    pub fn new(table: Weight) -> Embedding {
        Embedding { weight: table, name: None }
    }
}

impl Layer for Embedding {
    /// `ids` is i32.
    fn forward<'b>(&self, ids: Value<'b>) -> Value<'b> {
        let b = ids.builder();
        scoped(b, self.name(), || b.param("weight", self.weight.clone()).gather(ids, 0, 0))
    }

    fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }
}

macro_rules! norm {
    ($ty:ident, $eps:expr, $method:ident, $doc:literal) => {
        #[doc = $doc]
        ///
        /// A missing scale or bias is the shared identity vector (ones, zeros).
        #[derive(Debug, Clone)]
        pub struct $ty {
            pub weight: Option<Weight>,
            pub bias: Option<Weight>,
            pub eps: f32,
            /// The trailing dims it normalizes over.
            pub normalized_shape: Vec<usize>,
            pub name: Option<String>,
        }

        impl $ty {
            /// Scaled by `weight`, over its shape.
            pub fn new(weight: Weight) -> $ty {
                $ty { normalized_shape: weight.shape(), weight: Some(weight), bias: None, eps: $eps, name: None }
            }

            /// Unscaled, over the trailing `normalized_shape`.
            pub fn identity(normalized_shape: &[usize]) -> $ty {
                $ty { weight: None, bias: None, eps: $eps, normalized_shape: normalized_shape.to_vec(), name: None }
            }

            pub fn with_bias(mut self, bias: Weight) -> $ty {
                self.bias = Some(bias);
                self
            }

            pub fn eps(mut self, eps: f32) -> $ty {
                self.eps = eps;
                self
            }
        }

        impl Layer for $ty {
            fn forward<'b>(&self, x: Value<'b>) -> Value<'b> {
                let b = x.builder();
                scoped(b, self.name(), || {
                    let width = self.normalized_shape.iter().product();
                    let g = match &self.weight {
                        Some(w) => b.param("weight", w.clone()),
                        None => b.ones(width),
                    };
                    let bt = match &self.bias {
                        Some(w) => b.param("bias", w.clone()),
                        None => b.zeros(width),
                    };
                    x.$method(g, bt, self.eps, &self.normalized_shape)
                })
            }

            fn name(&self) -> Option<&str> {
                self.name.as_deref()
            }
        }
    };
}

norm!(LayerNorm, 1e-5, layer_norm, "`(x - mean) / sqrt(var + eps) * scale + bias` over the trailing dims.");
norm!(RmsNorm, 1e-6, rms_norm, "`x / sqrt(mean(x²) + eps) * scale + bias` over the trailing dims.");

/// A 1-D convolution, NLC, weight `[k, c_in / groups, c_out]`.
#[derive(Debug, Clone)]
pub struct Conv1d {
    pub weight: Weight,
    pub bias: Option<Weight>,
    pub opts: graph::Conv1d,
    pub name: Option<String>,
}

impl Conv1d {
    pub fn new(weight: Weight) -> Conv1d {
        Conv1d { weight, bias: None, opts: graph::Conv1d::default(), name: None }
    }

    pub fn with_bias(mut self, bias: Weight) -> Conv1d {
        self.bias = Some(bias);
        self
    }

    pub fn opts(mut self, opts: graph::Conv1d) -> Conv1d {
        self.opts = opts;
        self
    }

    /// One filter per channel: a `[k, 1, channels]` weight, `channels` groups.
    /// The groups come from the weight, so they cannot be set wrong.
    pub fn depthwise(mut self) -> crate::Result<Conv1d> {
        let shape = self.weight.shape();
        let [_, 1, channels] = shape[..] else {
            return Err(Error::invalid(
                "nn::Conv1d::depthwise",
                format!("a depthwise weight is [k, 1, channels], not {shape:?}"),
            ));
        };
        self.opts.groups = channels;
        Ok(self)
    }

    /// Padded on the left only, by `(k - 1) * dilation`: no output frame reads a
    /// later input frame, which is what streaming needs.
    pub fn causal(mut self) -> Conv1d {
        let k = self.weight.shape().first().copied().unwrap_or(1);
        self.opts.pad_left = k.saturating_sub(1) * self.opts.dilation;
        self.opts.pad_right = 0;
        self
    }
}

impl Layer for Conv1d {
    fn forward<'b>(&self, x: Value<'b>) -> Value<'b> {
        let b = x.builder();
        scoped(b, self.name(), || {
            let bias = self.bias.as_ref().map(|w| b.param("bias", w.clone()));
            x.conv1d(b.param("weight", self.weight.clone()), bias, self.opts)
        })
    }

    fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }
}

/// A 2-D convolution, NHWC, weight `[k_h, k_w, c_in / groups, c_out]`.
#[derive(Debug, Clone)]
pub struct Conv2d {
    pub weight: Weight,
    pub bias: Option<Weight>,
    pub opts: graph::Conv2d,
    pub name: Option<String>,
}

impl Conv2d {
    pub fn new(weight: Weight) -> Conv2d {
        Conv2d { weight, bias: None, opts: graph::Conv2d::default(), name: None }
    }

    pub fn with_bias(mut self, bias: Weight) -> Conv2d {
        self.bias = Some(bias);
        self
    }

    pub fn opts(mut self, opts: graph::Conv2d) -> Conv2d {
        self.opts = opts;
        self
    }
}

impl Layer for Conv2d {
    fn forward<'b>(&self, x: Value<'b>) -> Value<'b> {
        let b = x.builder();
        scoped(b, self.name(), || {
            let bias = self.bias.as_ref().map(|w| b.param("bias", w.clone()));
            x.conv2d(b.param("weight", self.weight.clone()), bias, self.opts)
        })
    }

    fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }
}

/// 2-D max pooling, NHWC. It holds no weights, so it has no name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MaxPool2d {
    pub opts: graph::MaxPool2d,
}

impl MaxPool2d {
    /// A `height` × `width` window, moved by its own size.
    pub fn new(height: usize, width: usize) -> MaxPool2d {
        let mut opts = graph::MaxPool2d::new(height, width);
        opts.stride = (height, width);
        MaxPool2d { opts }
    }

    pub fn opts(mut self, opts: graph::MaxPool2d) -> MaxPool2d {
        self.opts = opts;
        self
    }
}

impl Layer for MaxPool2d {
    fn forward<'b>(&self, x: Value<'b>) -> Value<'b> {
        x.max_pool2d(self.opts)
    }

    fn has_weights(&self) -> bool {
        false
    }
}

/// One LSTM step, PyTorch's gates (input, forget, cell, output). Weights are
/// aion's layout: `weight_ih` `[input, 4h]`, `weight_hh` `[h, 4h]`, biases
/// `[4h]`. Built from matmuls and elementwise ops: there is no LSTM op.
#[derive(Debug, Clone)]
pub struct LstmCell {
    pub weight_ih: Weight,
    pub weight_hh: Weight,
    /// `bias_ih`, `bias_hh`: both or neither.
    pub bias: Option<(Weight, Weight)>,
    pub name: Option<String>,
}

impl LstmCell {
    pub fn new(weight_ih: Weight, weight_hh: Weight) -> LstmCell {
        LstmCell { weight_ih, weight_hh, bias: None, name: None }
    }

    pub fn with_bias(mut self, bias_ih: Weight, bias_hh: Weight) -> LstmCell {
        self.bias = Some((bias_ih, bias_hh));
        self
    }

    /// The hidden width, from `weight_hh`'s `[h, 4h]`.
    pub fn hidden_size(&self) -> Option<usize> {
        let ih = self.weight_ih.shape();
        match (&ih[..], &self.weight_hh.shape()[..]) {
            ([_, gates], [h, gates_hh]) if gates == gates_hh && *gates == 4 * h && *h > 0 => Some(*h),
            _ => None,
        }
    }

    /// The step's `(h, c)` from input `x` and the previous `h` and `c`.
    pub fn forward<'b>(&self, x: Value<'b>, h: Value<'b>, c: Value<'b>) -> (Value<'b>, Value<'b>) {
        let b = x.builder();
        let Some(hidden) = self.hidden_size() else {
            b.fail(Error::invalid(
                "nn::LstmCell",
                format!(
                    "weight_ih must be [input, 4h] and weight_hh [h, 4h], not {:?} and {:?}",
                    self.weight_ih.shape(),
                    self.weight_hh.shape()
                ),
            ));
            return (b.dead(), b.dead());
        };
        scoped(b, self.name.as_deref(), || {
            let w_ih = b.param("weight_ih", self.weight_ih.clone());
            let w_hh = b.param("weight_hh", self.weight_hh.clone());
            let bias =
                self.bias.as_ref().map(|(ih, hh)| (b.param("bias_ih", ih.clone()), b.param("bias_hh", hh.clone())));
            let mut gates = x.matmul(w_ih) + h.matmul(w_hh);
            if let Some((b_ih, b_hh)) = bias {
                gates = gates + b_ih + b_hh;
            }
            let i = gates.slice_last(0, hidden).sigmoid();
            let f = gates.slice_last(hidden, hidden).sigmoid();
            let g = gates.slice_last(2 * hidden, hidden).tanh();
            let o = gates.slice_last(3 * hidden, hidden).sigmoid();
            let c_t = f * c + i * g;
            (o * c_t.tanh(), c_t)
        })
    }
}

/// An elementwise activation, as a layer. It holds no weights, so it has no
/// name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum Activation {
    Relu,
    Gelu,
    #[default]
    Silu,
    Sigmoid,
    Tanh,
    Sqrt,
    /// The natural log.
    Log,
}

impl Layer for Activation {
    fn forward<'b>(&self, x: Value<'b>) -> Value<'b> {
        match self {
            Activation::Relu => x.relu(),
            Activation::Gelu => x.gelu(),
            Activation::Silu => x.silu(),
            Activation::Sigmoid => x.sigmoid(),
            Activation::Tanh => x.tanh(),
            Activation::Sqrt => x.sqrt(),
            Activation::Log => x.ln(),
        }
    }

    fn has_weights(&self) -> bool {
        false
    }
}

named!(Linear, Embedding, LayerNorm, RmsNorm, Conv1d, Conv2d, LstmCell);

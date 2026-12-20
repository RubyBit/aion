// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! Neural-network layers over `api.Builder`, the same set, names and ops as the
//! Python and Rust `nn`.
//!
//! A layer is a struct literal of its weights (`Tensor`s) and settings; it holds
//! nothing of any builder. `forward` binds its weights into the builder of the value
//! it is given, under the layer's path, and adds its ops:
//!
//!     const fc1: nn.Linear = .{ .weight = w1, .bias = b1, .name = "fc1" };
//!     const mlp: nn.GatedMLP = .{
//!         .gate_proj = .{ .weight = g },
//!         .up_proj = .{ .weight = u },
//!         .down_proj = .{ .weight = d },
//!         .name = "mlp",
//!     };
//!     const y = try mlp.forward(&bld, try fc1.forward(&bld, x));
//!
//! Weights land at `fc1/weight` and `mlp/gate_proj/weight`: a layer's path is its
//! `name`, or the field it sits in. Binding a tensor bound before gives the same
//! weight, so a layer called twice, or a table tied to an output head, is one weight.
//! An unnamed layer adds no path, and two of them in one scope name the same weight
//! twice, which the builder refuses: nothing is numbered.
//!
//! Weight layouts are Aion's: `Linear` is `[out, in]`, conv1d `[k, c_in/groups,
//! c_out]` (NLC), conv2d `[k_h, k_w, c_in/groups, c_out]` (NHWC).

const layer_mod = @import("nn/layer.zig");
const linear_mod = @import("nn/linear.zig");
const norm_mod = @import("nn/norm.zig");
const conv_mod = @import("nn/conv.zig");
const recurrent_mod = @import("nn/recurrent.zig");
const activation_mod = @import("nn/activation.zig");
const container_mod = @import("nn/container.zig");
const mlp_mod = @import("nn/mlp.zig");
const attention_mod = @import("nn/attention.zig");
const functional_mod = @import("nn/functional.zig");

pub const Builder = layer_mod.Builder;
pub const TensorRef = layer_mod.TensorRef;
pub const Tensor = layer_mod.Tensor;
pub const DType = layer_mod.DType;
pub const Error = layer_mod.Error;

// --- projections / lookup ---------------------------------------------------
pub const Linear = linear_mod.Linear;
pub const Embedding = linear_mod.Embedding;

// --- normalization ----------------------------------------------------------
pub const LayerNorm = norm_mod.LayerNorm;
pub const RMSNorm = norm_mod.RMSNorm;

// --- convolution and pooling ------------------------------------------------
pub const Conv1D = conv_mod.Conv1D;
pub const Conv2D = conv_mod.Conv2D;
pub const MaxPool2D = conv_mod.MaxPool2D;
pub const PadMode = conv_mod.PadMode;

// --- recurrent --------------------------------------------------------------
pub const LSTMCell = recurrent_mod.LSTMCell;
pub const LSTMState = recurrent_mod.LSTMState;

// --- activations ------------------------------------------------------------
pub const Activation = activation_mod.Activation;
pub const ActivationKind = activation_mod.Kind;

// --- containers -------------------------------------------------------------
pub const Sequential = container_mod.Sequential;
pub const Residual = container_mod.Residual;

// --- feed-forward blocks ----------------------------------------------------
pub const FeedForward = mlp_mod.FeedForward;
pub const GatedMLP = mlp_mod.GatedMLP;
pub const GLU = mlp_mod.GLU;

// --- attention --------------------------------------------------------------
pub const RoPE = attention_mod.RoPE;
pub const AxialRoPE = attention_mod.AxialRoPE;
pub const KVCache = attention_mod.KVCache;
pub const Attention = attention_mod.Attention;
pub const RelPosSelfAttention = attention_mod.RelPosSelfAttention;

// --- constant-bearing helpers -----------------------------------------------
pub const scale = functional_mod.scale;
pub const shift = functional_mod.shift;
pub const softcap = functional_mod.softcap;

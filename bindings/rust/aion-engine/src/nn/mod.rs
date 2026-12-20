// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

//! Layers for building models with a [`Builder`], the
//! same set as aion's Python and Zig `nn`, binding the same weights under the
//! same names, so a model built in any of the three exports the same package.
//!
//! A layer is its [`Weight`](crate::graph::Weight)s and settings, nothing tied to a builder: calling
//! it binds its weights into the builder its input belongs to.
//!
//! ```
//! use aion_engine::graph::{Builder, Weight};
//! use aion_engine::nn::{Activation, FeedForward, Layer, Linear};
//! use aion_engine::{Context, DType, Device};
//!
//! # fn main() -> aion_engine::Result<()> {
//! let ffn = FeedForward::new(
//!     Linear::new(Weight::new(&[8, 4], vec![0.1f32; 32])?),
//!     Linear::new(Weight::new(&[4, 8], vec![0.1f32; 32])?),
//! )
//! .act(Activation::Gelu)
//! .named("ffn");
//!
//! let ctx = Context::cpu(1)?;
//! let b = Builder::new(&ctx)?;
//! let x = b.input("x", DType::F32, &[1, 4]);
//! b.output("y", ffn.forward(x));
//! assert!(b.has_param("ffn/fc1/weight"));
//! let model = b.compile(Device::Cpu)?;
//! # Ok(())
//! # }
//! ```
//!
//! # Names
//!
//! A layer's weights are named by where it sits: its own name if it was given
//! one ([`named`](Linear::named)), else the field that holds it in a layer
//! that contains it (`fc1`, `q_proj`), or its position in a [`Sequential`]. A
//! layer with no name binds in its caller's scope, so two unnamed layers there
//! name the same weight twice, which the builder refuses: nothing is numbered,
//! so adding a layer renames no other weight.
//!
//! A [`Weight`](crate::graph::Weight) is a weight's identity: a layer called twice reads one weight,
//! and an output head given its embedding's `Weight` reads the same table.

mod attention;
mod container;
mod functional;
mod layers;
mod mlp;

pub use crate::graph::Rope;
pub use attention::{Attention, AxialRope, KvCache, KvCacheOptions, RelPosSelfAttention};
pub use container::{Residual, Sequential};
pub use functional::{scale, shift, softcap};
pub use layers::{Activation, Conv1d, Conv2d, Embedding, LayerNorm, Linear, LstmCell, MaxPool2d, RmsNorm};
pub use mlp::{FeedForward, GatedMlp, Glu};

use crate::graph::{Builder, Value};

/// A layer that maps one value to one, so it composes in a [`Sequential`] or a
/// [`Residual`].
pub trait Layer {
    fn forward<'b>(&self, x: Value<'b>) -> Value<'b>;

    /// The name it was given; without one it binds in its caller's scope.
    fn name(&self) -> Option<&str> {
        None
    }

    /// Whether it binds weights. One that does not (an activation, a pool) has
    /// no name, and a container adds no scope for it: a path level would hold
    /// no weight and only deepen its ops' names.
    fn has_weights(&self) -> bool {
        true
    }
}

/// `f` in the scope `name`, or in the caller's when there is none.
fn scoped<R>(b: &Builder, name: Option<&str>, f: impl FnOnce() -> R) -> R {
    match name {
        Some(n) => b.scope(n, f),
        None => f(),
    }
}

/// Run a contained layer as the field `field`: in its own name if it has one,
/// else in one scope named after the field.
fn field<R>(b: &Builder, child: Option<&str>, field: &str, f: impl FnOnce() -> R) -> R {
    match child {
        Some(_) => f(),
        None => b.scope(field, f),
    }
}

/// [`field`] for any [`Layer`], which adds no scope for one without weights.
fn child<'b, L: Layer + ?Sized>(layer: &L, name: &str, x: Value<'b>) -> Value<'b> {
    if layer.has_weights() { field(x.builder(), layer.name(), name, || layer.forward(x)) } else { layer.forward(x) }
}

/// `named` and [`Layer::name`] for a layer with a `name` field.
macro_rules! named {
    ($($ty:ty),* $(,)?) => {$(
        impl $ty {
            /// Name the layer: its weights bind under `name`.
            pub fn named(mut self, name: impl Into<String>) -> Self {
                self.name = Some(name.into());
                self
            }
        }
    )*};
}
pub(crate) use named;

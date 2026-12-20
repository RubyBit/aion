// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

use super::{Activation, Layer, Linear, field, named, scoped};
use crate::Error;
use crate::graph::Value;

/// `fc2(act(fc1(x)))`, the plain two-matmul feed-forward block.
#[derive(Debug, Clone)]
pub struct FeedForward {
    pub fc1: Linear,
    pub fc2: Linear,
    pub act: Activation,
    pub name: Option<String>,
}

impl FeedForward {
    /// With [`Activation::Silu`].
    pub fn new(fc1: Linear, fc2: Linear) -> FeedForward {
        FeedForward { fc1, fc2, act: Activation::Silu, name: None }
    }

    pub fn act(mut self, act: Activation) -> FeedForward {
        self.act = act;
        self
    }
}

impl Layer for FeedForward {
    fn forward<'b>(&self, x: Value<'b>) -> Value<'b> {
        let b = x.builder();
        scoped(b, self.name(), || {
            let h = field(b, self.fc1.name(), "fc1", || self.fc1.forward(x));
            let h = self.act.forward(h);
            field(b, self.fc2.name(), "fc2", || self.fc2.forward(h))
        })
    }

    fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }
}

/// `down_proj(act(gate_proj(x)) * up_proj(x))`: SwiGLU with
/// [`Activation::Silu`], GeGLU with [`Activation::Gelu`]. The gate and up
/// projections are separate, the way checkpoints ship them; the compiler fuses
/// the activation and the multiply where a fused kernel applies.
#[derive(Debug, Clone)]
pub struct GatedMlp {
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
    pub act: Activation,
    pub name: Option<String>,
}

impl GatedMlp {
    /// With [`Activation::Silu`].
    pub fn new(gate_proj: Linear, up_proj: Linear, down_proj: Linear) -> GatedMlp {
        GatedMlp { gate_proj, up_proj, down_proj, act: Activation::Silu, name: None }
    }

    pub fn act(mut self, act: Activation) -> GatedMlp {
        self.act = act;
        self
    }
}

impl Layer for GatedMlp {
    fn forward<'b>(&self, x: Value<'b>) -> Value<'b> {
        let b = x.builder();
        if self.gate_proj.out_features() != self.up_proj.out_features() {
            b.fail(Error::invalid(
                "nn::GatedMlp",
                format!(
                    "gate_proj and up_proj must be one width, not {:?} and {:?}",
                    self.gate_proj.weight.shape(),
                    self.up_proj.weight.shape()
                ),
            ));
            return b.dead();
        }
        scoped(b, self.name(), || {
            let g = field(b, self.gate_proj.name(), "gate_proj", || self.gate_proj.forward(x));
            let u = field(b, self.up_proj.name(), "up_proj", || self.up_proj.forward(x));
            let gated = self.act.forward(g) * u;
            field(b, self.down_proj.name(), "down_proj", || self.down_proj.forward(gated))
        })
    }

    fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }
}

/// `a * sigmoid(g)`, where `a` and `g` are the two halves of one projection,
/// split along the last axis.
#[derive(Debug, Clone)]
pub struct Glu {
    pub proj: Linear,
    pub name: Option<String>,
}

impl Glu {
    pub fn new(proj: Linear) -> Glu {
        Glu { proj, name: None }
    }
}

impl Layer for Glu {
    fn forward<'b>(&self, x: Value<'b>) -> Value<'b> {
        let b = x.builder();
        let Some(half) = self.proj.out_features().filter(|n| n % 2 == 0 && *n > 0).map(|n| n / 2) else {
            b.fail(Error::invalid(
                "nn::Glu",
                format!("the projection must be [even width, in], not {:?}", self.proj.weight.shape()),
            ));
            return b.dead();
        };
        scoped(b, self.name(), || {
            let both = field(b, self.proj.name(), "proj", || self.proj.forward(x));
            let a = both.slice_last(0, half);
            let g = both.slice_last(half, half);
            g.sigmoid() * a
        })
    }

    fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }
}

named!(FeedForward, GatedMlp, Glu);

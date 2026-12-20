// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

use super::{Layer, child, named, scoped};
use crate::Error;
use crate::graph::Value;

/// Layers applied in order. One without a name is named by its position, so a
/// `Sequential` named `block` binds `block/0/weight`, `block/1/weight`, ...
#[derive(Default)]
pub struct Sequential {
    pub layers: Vec<Box<dyn Layer>>,
    pub name: Option<String>,
}

impl std::fmt::Debug for Sequential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sequential").field("layers", &self.layers.len()).field("name", &self.name).finish()
    }
}

impl Sequential {
    pub fn new() -> Sequential {
        Sequential::default()
    }

    /// Append `layer`.
    pub fn push(mut self, layer: impl Layer + 'static) -> Sequential {
        self.layers.push(Box::new(layer));
        self
    }
}

impl Layer for Sequential {
    fn forward<'b>(&self, x: Value<'b>) -> Value<'b> {
        let b = x.builder();
        scoped(b, self.name(), || {
            self.layers.iter().enumerate().fold(x, |x, (i, l)| child(l.as_ref(), &i.to_string(), x))
        })
    }

    fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }
}

/// `x + scale * body(x)`, the body named `body`. `scale` covers the macaron
/// Conformer's half-weighted branches; it is one shared one-element constant.
#[derive(Debug, Clone)]
pub struct Residual<L> {
    pub body: L,
    pub scale: f32,
    pub name: Option<String>,
}

impl<L: Layer> Residual<L> {
    pub fn new(body: L) -> Residual<L> {
        Residual { body, scale: 1.0, name: None }
    }

    pub fn scale(mut self, scale: f32) -> Residual<L> {
        self.scale = scale;
        self
    }

    /// Name the layer: its weights bind under `name`.
    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }
}

impl<L: Layer> Layer for Residual<L> {
    fn forward<'b>(&self, x: Value<'b>) -> Value<'b> {
        let b = x.builder();
        if !self.scale.is_finite() {
            b.fail(Error::invalid("nn::Residual", format!("scale {} is not finite", self.scale)));
            return b.dead();
        }
        scoped(b, self.name(), || {
            let y = child(&self.body, "body", x);
            let y = if self.scale == 1.0 { y } else { y * self.scale };
            x + y
        })
    }

    fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }
}

named!(Sequential);

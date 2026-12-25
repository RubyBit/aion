// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

use super::Builder;
use crate::error::Error;
use crate::model::read_name;
use aion_engine_sys as sys;
use std::fmt;
use std::ops::{Add, Div, Mul, Sub};
use sys::AionDimOp as Op;

/// The length of one axis: a fixed size, or one that follows from an axis some input
/// declared [`dynamic`](super::Value::dynamic), such as `seq` or `(seq + 1) // 2`.
///
/// Arithmetic gives the length of an axis that follows from it, for
/// [`reshape`](super::Value::reshape) and [`slice`](super::Value::slice) to take:
///
/// ```
/// # use aion_engine::{Context, DType, graph::Builder};
/// # let ctx = Context::cpu(1)?;
/// # let b = Builder::new(&ctx)?;
/// let x = b.input("x", DType::F32, &[1, 4, 6, 8]).dynamic(1, "h").dynamic(2, "w");
/// let d = x.dims()?;
/// let patches = x.reshape([d[0], d[1] * d[2], d[3]]);
/// assert_eq!(patches.dims()?[1].to_string(), "h * w");
/// # Ok::<(), aion_engine::Error>(())
/// ```
///
/// Dividing rounds down. A length with no value, one below zero or divided by zero, is
/// an error the builder keeps.
#[derive(Clone, Copy)]
pub struct Dim<'b> {
    /// The builder that knows the formula; a fixed length needs none.
    b: Option<&'b Builder>,
    raw: sys::AionDim,
}

impl<'b> Dim<'b> {
    pub(super) fn new(b: &'b Builder, raw: sys::AionDim) -> Dim<'b> {
        Dim { b: (raw.formula != 0).then_some(b), raw }
    }

    /// The length while the graph is authored.
    pub fn size(self) -> usize {
        self.raw.size
    }

    /// Whether it can differ from run to run.
    pub fn is_dynamic(self) -> bool {
        self.b.is_some()
    }

    /// The larger of the two.
    pub fn max(self, other: impl Into<Dim<'b>>) -> Dim<'b> {
        self.op(Op::AION_DIM_MAX, other.into(), usize::max)
    }

    fn op(self, op: Op, rhs: Dim<'b>, fixed: impl FnOnce(usize, usize) -> usize) -> Dim<'b> {
        let Some(b) = self.b.or(rhs.b) else { return fixed(self.raw.size, rhs.raw.size).into() };
        let (Some(l), Some(r)) = (b.raw_dim(self), b.raw_dim(rhs)) else { return self };
        let mut out = l;
        // SAFETY: a live builder, whose formulas `raw_dim` checked these are.
        if !b.ok(unsafe { sys::aion_builder_dim_op(b.ptr.as_ptr(), op, l, r, &mut out) }) {
            return self;
        }
        Dim::new(b, out)
    }
}

impl Builder {
    /// `d` for the C API, or `None` once the builder has failed or if `d` is a length in
    /// another builder.
    pub(super) fn raw_dim(&self, d: Dim<'_>) -> Option<sys::AionDim> {
        if d.b.is_some_and(|b| !std::ptr::eq(b, self)) {
            self.fail(Error::invalid("dim", "a length in another Builder"));
        }
        (!self.failed()).then_some(d.raw)
    }

    pub(super) fn raw_dims<'b, D: Into<Dim<'b>>>(
        &self,
        dims: impl IntoIterator<Item = D>,
    ) -> Option<Vec<sys::AionDim>> {
        dims.into_iter().map(|d| self.raw_dim(d.into())).collect()
    }
}

impl From<usize> for Dim<'_> {
    fn from(size: usize) -> Self {
        Dim { b: None, raw: sys::AionDim { size, formula: 0 } }
    }
}

macro_rules! arithmetic {
    ($($trait:ident $method:ident $op:ident),*) => {$(
        impl<'b, D: Into<Dim<'b>>> $trait<D> for Dim<'b> {
            type Output = Dim<'b>;
            fn $method(self, rhs: D) -> Dim<'b> {
                self.op(Op::$op, rhs.into(), <usize as $trait>::$method)
            }
        }

        impl<'b> $trait<Dim<'b>> for usize {
            type Output = Dim<'b>;
            fn $method(self, rhs: Dim<'b>) -> Dim<'b> {
                $trait::$method(Dim::from(self), rhs)
            }
        }
    )*};
}

arithmetic!(Add add AION_DIM_ADD, Sub sub AION_DIM_SUB, Mul mul AION_DIM_MUL, Div div AION_DIM_FLOOR_DIV);

/// The same formula in the same builder, or the same fixed size.
impl PartialEq for Dim<'_> {
    fn eq(&self, other: &Self) -> bool {
        match (self.b, other.b) {
            (Some(a), Some(b)) => std::ptr::eq(a, b) && self.raw.formula == other.raw.formula,
            (None, None) => self.raw.size == other.raw.size,
            _ => false,
        }
    }
}

impl Eq for Dim<'_> {}

impl PartialEq<usize> for Dim<'_> {
    fn eq(&self, size: &usize) -> bool {
        *self == Dim::from(*size)
    }
}

impl fmt::Display for Dim<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Some(b) = self.b else { return write!(f, "{}", self.raw.size) };
        // SAFETY: a live builder and its own formula; `read_name` passes `cap` bytes.
        let text =
            read_name(|buf, cap, len| unsafe { sys::aion_builder_dim_text(b.ptr.as_ptr(), self.raw, buf, cap, len) });
        f.write_str(&text.map_err(|_| fmt::Error)?)
    }
}

impl fmt::Debug for Dim<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

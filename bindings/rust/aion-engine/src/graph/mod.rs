// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

//! Build models: declare inputs and weights, apply operations to [`Value`]s,
//! name the outputs, then [`compile`](Builder::compile) to a [`Model`] or
//! [`export`](Builder::export) a `.aion` package.
//!
//! ```
//! use aion_engine::graph::{Builder, Weight};
//! use aion_engine::{Context, DType, Device, Input};
//!
//! # fn main() -> aion_engine::Result<()> {
//! let ctx = Context::cpu(1)?;
//! let b = Builder::new(&ctx)?;
//! let x = b.input("x", DType::F32, &[1, 4]);
//! let w = b.param("w", Weight::new(&[4, 4], vec![0.5f32; 16])?);
//! b.output("y", (x.matmul(w) + 1.0).relu());
//! let model = b.compile(Device::Cpu)?;
//!
//! let mut s = model.session()?;
//! s.run(&[("x", Input::array(&[[1.0f32, 2.0, 3.0, 4.0]]))])?;
//! assert_eq!(&*s.output("y")?.view::<f32>()?, &[6.0; 4]);
//! # Ok(())
//! # }
//! ```
//!
//! # Errors
//!
//! An operation returns a [`Value`], not a `Result`: the first failure is kept,
//! later operations do nothing, and [`compile`](Builder::compile),
//! [`export`](Builder::export) and [`check`](Builder::check) return it. So
//! graphs read as the maths does, and the error still names the call that
//! failed. A value's [`shape`](Value::shape) is known as soon as it is made.
//!
//! # Names
//!
//! A weight's name, qualified by the open [`scope`](Builder::scope)s
//! (`layers.3/attn/weight`), is its key in the package: loading and swapping
//! weights by name look it up. So one name is one weight: binding a different
//! weight under a name already taken is an error, while binding the same
//! [`Weight`] (or a clone of it) again returns the value it already has.

mod ops;
mod weight;

pub use ops::{Attention, Conv1d, Conv2d, MaxPool2d, PadMode, RelPosAttention, Rope, Stft, Window};
pub use weight::Weight;

use crate::context::{Context, c_path};
use crate::error::{Error, Result, Status, check};
use crate::model::{Device, Model, read_name};
use crate::tensor::DType;
use aion_engine_sys as sys;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CString, c_char};
use std::path::Path;
use std::ptr::NonNull;

/// Builds one graph. Every [`Value`] borrows the builder that made it.
///
/// A builder moves between threads but is used from one at a time. Dropping it
/// leaves models compiled from it working.
pub struct Builder {
    ptr: NonNull<sys::AionBuilder>,
    ctx: Context,
    error: RefCell<Option<Error>>,
    /// The weights bound so far, by [`Weight::key`], with the value each got.
    /// The `Weak` keeps a key's address from being reused while it is held.
    weights: RefCell<HashMap<WeightKey, (std::sync::Weak<weight::Data>, u32)>>,
}

/// A weight's identity: [`Weight::key`].
type WeightKey = (usize, Option<DType>);

// SAFETY: aion serializes builder calls behind the context's lock; `RefCell`
// keeps the builder to one thread at a time.
unsafe impl Send for Builder {}

impl Drop for Builder {
    fn drop(&mut self) {
        // SAFETY: owned; values borrow the builder, so none outlive it.
        unsafe { sys::aion_builder_destroy(self.ptr.as_ptr()) }
    }
}

impl std::fmt::Debug for Builder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Builder").field("error", &self.error.borrow()).finish_non_exhaustive()
    }
}

/// A value in a [`Builder`]'s graph: an input, a weight, or what an operation
/// computes. Copy it freely; it is a handle.
///
/// It borrows its builder, so it cannot outlive it:
///
/// ```compile_fail
/// # use aion_engine::{Context, DType, graph::Builder};
/// # let ctx = Context::cpu(1).unwrap();
/// let x = {
///     let b = Builder::new(&ctx).unwrap();
///     b.input("x", DType::F32, &[1])
/// };
/// ```
///
/// nor leave the thread that builds with it:
///
/// ```compile_fail
/// # use aion_engine::{Context, DType, graph::Builder};
/// # let ctx = Context::cpu(1).unwrap();
/// let b = Builder::new(&ctx).unwrap();
/// let x = b.input("x", DType::F32, &[1]);
/// std::thread::scope(|s| {
///     s.spawn(move || x.relu());
/// });
/// ```
#[derive(Clone, Copy)]
pub struct Value<'b> {
    b: &'b Builder,
    id: u32,
}

impl std::fmt::Debug for Value<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Value({})", self.id)
    }
}

/// One axis of a shape: a fixed size, or a dim symbol some input declared
/// [`dynamic`](Value::dynamic), whose size is chosen per run.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Dim {
    Fixed(usize),
    Symbol(String),
}

impl From<usize> for Dim {
    fn from(n: usize) -> Dim {
        Dim::Fixed(n)
    }
}

impl From<&str> for Dim {
    fn from(name: &str) -> Dim {
        Dim::Symbol(name.to_owned())
    }
}

impl From<String> for Dim {
    fn from(name: String) -> Dim {
        Dim::Symbol(name)
    }
}

/// What the runtime does for an input, so callers need not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Role<'a> {
    /// A KV-style cache the runtime allocates, zeroed, and carries across runs.
    /// Give it a [`state_output`](Builder::state_output) for its update.
    SequenceCache {
        /// The time axis.
        axis: usize,
        /// A dim symbol declared on that axis, sized at load
        /// ([`LoadOptions::sequence_caches`](crate::LoadOptions::sequence_caches));
        /// `None` keeps the declared size.
        capacity: Option<&'a str>,
        /// May grow when a run needs more room.
        growable: bool,
        /// How many earlier positions must stay readable; 0 keeps all of them.
        retained_history_tokens: u32,
    },
    /// The i32 `[batch]` position the new entries are written at.
    CacheWriteIndex,
    /// The i32 `[batch]` end of what attention sees (write index + new tokens).
    CacheVisibleEnd,
    /// The i32 absolute positions of the new tokens, along `axis`.
    Positions { axis: usize },
    /// The input whose `axis` counts this run's new tokens.
    Tokens { axis: usize },
    /// Recurrent state (an LSTM's h and c), zeroed at the start.
    State,
}

/// The id a value gets once its builder has failed.
const DEAD: u32 = u32::MAX;

impl Builder {
    pub fn new(ctx: &Context) -> Result<Builder> {
        let mut out = std::ptr::null_mut();
        // SAFETY: a live context; `out` a valid out-parameter.
        check(unsafe { sys::aion_builder_create(ctx.as_ptr(), &mut out) })?;
        let ptr = NonNull::new(out).ok_or_else(|| Error::new(Status::Internal, "builder", "no builder returned"))?;
        Ok(Builder { ptr, ctx: ctx.clone(), error: RefCell::new(None), weights: RefCell::new(HashMap::new()) })
    }

    pub fn context(&self) -> &Context {
        &self.ctx
    }

    /// A runtime input of `dtype` and `shape`. Mark an axis
    /// [`dynamic`](Value::dynamic) to let runs choose its size; the size given
    /// here is then what shapes are worked out with while building.
    pub fn input(&self, name: &str, dtype: DType, shape: &[usize]) -> Value<'_> {
        let v =
            self.value(|b, out| unsafe { sys::aion_builder_input(b, dtype.to_c(), shape.len(), shape.as_ptr(), out) });
        v.named(name)
    }

    /// Bind `weight` as `name`, qualified by the open scopes. A weight bound
    /// before (the same [`Weight`] or a clone) returns the value it got then,
    /// under its first name.
    pub fn param(&self, name: &str, weight: Weight) -> Value<'_> {
        let key = weight.key();
        if let Some(&(_, id)) = self.weights.borrow().get(&key) {
            return if self.failed() { self.dead() } else { Value { b: self, id } };
        }
        let Some(name) = self.c_str("param", name) else { return self.dead() };
        let memory = weight.downgrade();
        let v = self.value(|b, out| weight.bind(b, &name, out));
        if v.id != DEAD {
            self.weights.borrow_mut().insert(key, (memory, v.id));
        }
        v
    }

    /// A one-element f32 constant, shared by every use of the same value: an
    /// operand broadcasts it. `x * 0.5` makes one.
    pub fn constant(&self, value: f32) -> Value<'_> {
        self.value(|b, out| unsafe { sys::aion_builder_constant(b, value, out) })
    }

    /// A shared `[len]` f32 vector of zeros: a norm's identity bias.
    pub fn zeros(&self, len: usize) -> Value<'_> {
        self.value(|b, out| unsafe { sys::aion_builder_filled_vec(b, len, 0.0, out) })
    }

    /// A shared `[len]` f32 vector of ones: a norm's identity scale.
    pub fn ones(&self, len: usize) -> Value<'_> {
        self.value(|b, out| unsafe { sys::aion_builder_filled_vec(b, len, 1.0, out) })
    }

    /// Run `f` with `name` added to the scope path, so the weights it binds
    /// are named `<path>/<name>/<weight>`.
    pub fn scope<R>(&self, name: &str, f: impl FnOnce() -> R) -> R {
        let Some(c) = self.c_str("scope", name) else { return f() };
        let mut depth = 0;
        // SAFETY: a live builder, a NUL-terminated name, a valid out-parameter.
        if !self.ok(unsafe { sys::aion_builder_begin_scope(self.ptr.as_ptr(), c.as_ptr(), &mut depth) }) {
            return f();
        }
        let _close = ScopeGuard { b: self, depth };
        f()
    }

    /// The open scopes, `/`-separated.
    pub fn scope_path(&self) -> String {
        let p = self.ptr.as_ptr();
        // SAFETY: a live builder; `read_name` passes a buffer of `cap` bytes.
        read_name(|buf, cap, len| unsafe { sys::aion_builder_scope_path(p, buf, cap, len) }).unwrap_or_default()
    }

    /// Whether a weight is bound under this full name.
    pub fn has_param(&self, name: &str) -> bool {
        let Ok(c) = CString::new(name) else { return false };
        let mut found = 0u8;
        // SAFETY: a live builder, a NUL-terminated name, a valid out-parameter.
        let status = unsafe { sys::aion_builder_has_param_named(self.ptr.as_ptr(), c.as_ptr(), &mut found) };
        status == sys::AionStatus::AION_OK && found != 0
    }

    /// `then()` where the i32 `[1]` `cond` is nonzero, `otherwise()` where it is
    /// zero; only that branch runs. Branches read outer values directly and do
    /// not nest.
    pub fn if_else<'b>(
        &'b self,
        cond: Value<'b>,
        then: impl FnOnce() -> Value<'b>,
        otherwise: impl FnOnce() -> Value<'b>,
    ) -> Value<'b> {
        let Some(then) = self.region(|| vec![then()]) else { return self.dead() };
        let Some(otherwise) = self.region(|| vec![otherwise()]) else { return self.dead() };
        let Some([cond]) = self.ids([cond]) else { return self.dead() };
        self.value(|b, out| unsafe { sys::aion_builder_if(b, cond, then, otherwise, out) })
    }

    /// Run `body` `trips` times, each time on the values the last returned,
    /// starting from `init`. Returns the last values. `body` reads other outer
    /// values directly; loops do not nest.
    pub fn repeat<'b, const N: usize>(
        &'b self,
        init: [Value<'b>; N],
        trips: usize,
        body: impl FnOnce([Value<'b>; N]) -> [Value<'b>; N],
    ) -> [Value<'b>; N] {
        self.looped(init, trips, None, body)
    }

    /// [`repeat`](Builder::repeat) while `init[cond]`, an i32 `[1]`, is
    /// nonzero, checked before each trip, for at most `max_trips`.
    pub fn while_loop<'b, const N: usize>(
        &'b self,
        init: [Value<'b>; N],
        cond: usize,
        max_trips: usize,
        body: impl FnOnce([Value<'b>; N]) -> [Value<'b>; N],
    ) -> [Value<'b>; N] {
        self.looped(init, max_trips, Some((cond, true)), body)
    }

    /// [`while_loop`](Builder::while_loop), checked after each trip, so the
    /// body runs at least once.
    pub fn do_while<'b, const N: usize>(
        &'b self,
        init: [Value<'b>; N],
        cond: usize,
        max_trips: usize,
        body: impl FnOnce([Value<'b>; N]) -> [Value<'b>; N],
    ) -> [Value<'b>; N] {
        self.looped(init, max_trips, Some((cond, false)), body)
    }

    /// Name `value` an output.
    pub fn output(&self, name: &str, value: Value<'_>) {
        let Some(c) = self.c_str("output", name) else { return };
        let Some([v]) = self.ids([value]) else { return };
        // SAFETY: a live builder, a NUL-terminated name.
        self.ok(unsafe { sys::aion_builder_mark_output(self.ptr.as_ptr(), v, c.as_ptr()) });
    }

    /// Name `value` an output that each run writes back into `input`: state a
    /// session carries from run to run, such as a KV cache or a stream's carry.
    pub fn state_output(&self, name: &str, value: Value<'_>, input: Value<'_>) {
        self.output(name, value);
        let Some([v, input]) = self.ids([value, input]) else { return };
        // SAFETY: a live builder.
        self.ok(unsafe { sys::aion_builder_add_output_alias(self.ptr.as_ptr(), input, v) });
    }

    /// Give `input` a [`Role`].
    pub fn role(&self, input: Value<'_>, role: Role<'_>) {
        let Some([v]) = self.ids([input]) else { return };
        use sys::AionInputRoleKind as K;
        let (kind, axis, capacity, growable, retained) = match role {
            Role::SequenceCache { axis, capacity, growable, retained_history_tokens } => {
                (K::AION_ROLE_SEQUENCE_CACHE, Some(axis), capacity, growable, retained_history_tokens)
            }
            Role::CacheWriteIndex => (K::AION_ROLE_CACHE_WRITE_INDEX, None, None, false, 0),
            Role::CacheVisibleEnd => (K::AION_ROLE_CACHE_VISIBLE_END, None, None, false, 0),
            Role::Positions { axis } => (K::AION_ROLE_POSITIONS, Some(axis), None, false, 0),
            Role::Tokens { axis } => (K::AION_ROLE_TOKENS, Some(axis), None, false, 0),
            Role::State => (K::AION_ROLE_STATE, None, None, false, 0),
        };
        let capacity = match capacity {
            Some(name) => match self.c_str("role", name) {
                Some(c) => Some(c),
                None => return,
            },
            None => None,
        };
        let Some(axis) = axis.map(i32::try_from).transpose().ok() else {
            self.fail(Error::invalid("role", "axis out of range"));
            return;
        };
        // SAFETY: a live builder; the capacity name is NUL-terminated or null.
        self.ok(unsafe {
            sys::aion_builder_add_input_role(
                self.ptr.as_ptr(),
                v,
                kind,
                axis.unwrap_or(0),
                axis.is_some().into(),
                capacity.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
                1,
                growable.into(),
                retained,
            )
        });
    }

    /// A key and value stored in the package.
    pub fn metadata(&self, key: &str, value: &str) {
        let (Some(k), Some(v)) = (self.c_str("metadata", key), self.c_str("metadata", value)) else { return };
        // SAFETY: a live builder, NUL-terminated strings.
        self.ok(unsafe { sys::aion_builder_add_metadata(self.ptr.as_ptr(), k.as_ptr(), v.as_ptr()) });
    }

    /// Forget the outputs named so far, to compile or export others.
    pub fn clear_outputs(&self) {
        if self.failed() {
            return;
        }
        // SAFETY: a live builder.
        self.ok(unsafe { sys::aion_builder_clear_outputs(self.ptr.as_ptr()) });
    }

    /// The first failure so far, if any.
    pub fn check(&self) -> Result<()> {
        match &*self.error.borrow() {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }

    /// Compile the graph's outputs into a model on `device`, for the shapes
    /// declared: a dynamic axis takes its declared size here, and only an
    /// exported package serves other sizes.
    pub fn compile(&self, device: Device) -> Result<Model> {
        self.check()?;
        let (kind, index) = device.to_c();
        let mut out = std::ptr::null_mut();
        // SAFETY: a live builder; `out` a valid out-parameter.
        check(unsafe { sys::aion_builder_compile(self.ptr.as_ptr(), kind, index, &mut out) })?;
        Model::new(self.ctx.clone(), out)
    }

    /// Write the graph's outputs as a `.aion` package at `path` (relative paths
    /// are against the current directory).
    pub fn export(&self, path: impl AsRef<Path>) -> Result<()> {
        const CALL: &str = "export";
        self.check()?;
        let path = std::path::absolute(path.as_ref()).map_err(|e| Error::invalid(CALL, e))?;
        let path = c_path(&path).ok_or_else(|| Error::invalid(CALL, "the path is not valid UTF-8 or holds a NUL"))?;
        // SAFETY: a live builder, a NUL-terminated path.
        check(unsafe { sys::aion_builder_export_path_absolute(self.ptr.as_ptr(), path.as_ptr()) })
    }

    // --- internals ---

    pub(crate) fn failed(&self) -> bool {
        self.error.borrow().is_some()
    }

    /// Keep `e` if it is the first failure.
    pub(crate) fn fail(&self, e: Error) {
        let mut slot = self.error.borrow_mut();
        if slot.is_none() {
            *slot = Some(e);
        }
    }

    /// Whether `status` is OK; keeps the failure otherwise.
    fn ok(&self, status: sys::AionStatus) -> bool {
        match check(status) {
            Ok(()) => true,
            Err(e) => {
                self.fail(e);
                false
            }
        }
    }

    pub(crate) fn dead(&self) -> Value<'_> {
        Value { b: self, id: DEAD }
    }

    /// The value a C call writes, or a dead one once the builder has failed.
    fn value(&self, call: impl FnOnce(*mut sys::AionBuilder, &mut u32) -> sys::AionStatus) -> Value<'_> {
        if self.failed() {
            return self.dead();
        }
        let mut out = 0;
        if self.ok(call(self.ptr.as_ptr(), &mut out)) { Value { b: self, id: out } } else { self.dead() }
    }

    /// The ids of `values`, or `None` once the builder has failed or when one
    /// comes from another builder.
    fn ids<const N: usize>(&self, values: [Value<'_>; N]) -> Option<[u32; N]> {
        self.id_list(&values)?.try_into().ok()
    }

    fn id_list(&self, values: &[Value<'_>]) -> Option<Vec<u32>> {
        if self.failed() {
            return None;
        }
        if values.iter().any(|v| !std::ptr::eq(v.b, self)) {
            self.fail(Error::invalid("graph", "a value from another builder"));
            return None;
        }
        Some(values.iter().map(|v| v.id).collect())
    }

    fn c_str(&self, call: &str, s: &str) -> Option<CString> {
        if self.failed() {
            return None;
        }
        match CString::new(s) {
            Ok(c) => Some(c),
            Err(_) => {
                self.fail(Error::invalid(call, format!("{s:?} holds a NUL")));
                None
            }
        }
    }

    /// Build `body` as a region and return its id.
    fn region<'b>(&'b self, body: impl FnOnce() -> Vec<Value<'b>>) -> Option<u32> {
        if self.failed() {
            return None;
        }
        // SAFETY: a live builder.
        if !self.ok(unsafe { sys::aion_builder_begin_region(self.ptr.as_ptr()) }) {
            return None;
        }
        let outputs = {
            let _unwinding = PanicGuard(self);
            body()
        };
        let ids = self.id_list(&outputs)?;
        let mut region = 0;
        // SAFETY: a live builder; `ids` holds `ids.len()` value ids.
        self.ok(unsafe { sys::aion_builder_end_region(self.ptr.as_ptr(), ids.as_ptr(), ids.len(), &mut region) })
            .then_some(region)
    }

    fn looped<'b, const N: usize>(
        &'b self,
        init: [Value<'b>; N],
        trips: usize,
        cond: Option<(usize, bool)>,
        body: impl FnOnce([Value<'b>; N]) -> [Value<'b>; N],
    ) -> [Value<'b>; N] {
        let dead = [self.dead(); N];
        let (cond, has_cond, check_before) = match cond {
            Some((i, _)) if i >= N => {
                self.fail(Error::invalid("loop", format!("carry {i} as the condition, but there are {N}")));
                return dead;
            }
            Some((i, before)) => (i, 1u8, before),
            None => (0, 0, true),
        };
        let Some(body) = self.region(|| body(init).to_vec()) else { return dead };
        let Some(init) = self.ids(init) else { return dead };
        let mut out = [0u32; N];
        // SAFETY: a live builder; `init` and `out` hold N ids each.
        let status = unsafe {
            sys::aion_builder_loop(
                self.ptr.as_ptr(),
                init.as_ptr(),
                N,
                body,
                trips,
                cond,
                has_cond,
                check_before.into(),
                out.as_mut_ptr(),
            )
        };
        if self.ok(status) { out.map(|id| Value { b: self, id }) } else { dead }
    }
}

/// Closes a scope however its closure exits.
struct ScopeGuard<'a> {
    b: &'a Builder,
    depth: usize,
}

impl Drop for ScopeGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: a live builder; `depth` is what the scope opened at.
        let status = unsafe { sys::aion_builder_end_scope(self.b.ptr.as_ptr(), self.depth) };
        self.b.ok(status);
    }
}

/// Fails the builder when a region's closure panics, so a caller that catches
/// the panic gets an error rather than a half-built region.
struct PanicGuard<'a>(&'a Builder);

impl Drop for PanicGuard<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.fail(Error::new(Status::Internal, "region", "a closure building a region panicked"));
        }
    }
}

impl<'b> Value<'b> {
    /// The builder this value belongs to.
    pub fn builder(&self) -> &'b Builder {
        self.b
    }

    /// Name the value: an input's or output's name, a debug name otherwise.
    pub fn named(self, name: &str) -> Value<'b> {
        let Some(c) = self.b.c_str("named", name) else { return self };
        let Some([v]) = self.b.ids([self]) else { return self };
        // SAFETY: a live builder, a NUL-terminated name.
        self.b.ok(unsafe { sys::aion_builder_name(self.b.ptr.as_ptr(), v, c.as_ptr()) });
        self
    }

    /// Let runs choose this input's size along `axis`: the axis becomes the
    /// dim symbol `symbol`. Inputs sharing a symbol share the size.
    pub fn dynamic(self, axis: usize, symbol: &str) -> Value<'b> {
        let Some(c) = self.b.c_str("dynamic", symbol) else { return self };
        let Some([v]) = self.b.ids([self]) else { return self };
        // SAFETY: a live builder, a NUL-terminated symbol.
        self.b.ok(unsafe { sys::aion_builder_add_dim_symbol(self.b.ptr.as_ptr(), v, axis, c.as_ptr()) });
        self
    }

    /// The value's name: the full name of a weight (`layers.3/attn/weight`).
    pub fn name(&self) -> Result<String> {
        self.b.check()?;
        let (p, v) = (self.b.ptr.as_ptr(), self.id);
        // SAFETY: a live builder; `read_name` passes a buffer of `cap` bytes.
        read_name(|buf, cap, len| unsafe { sys::aion_builder_value_name(p, v, buf, cap, len) })
    }

    /// The shape, with a dynamic axis at its declared size.
    pub fn shape(&self) -> Result<Vec<usize>> {
        self.b.check()?;
        let p = self.b.ptr.as_ptr();
        let mut rank = 0;
        // SAFETY: a live builder; `dims` holds `rank` sizes.
        check(unsafe { sys::aion_builder_value_rank(p, self.id, &mut rank) })?;
        let mut dims = vec![0usize; rank];
        check(unsafe { sys::aion_builder_value_shape(p, self.id, dims.as_mut_ptr(), rank) })?;
        Ok(dims)
    }

    /// The shape as authored: a dynamic axis as its symbol. Pass it on to
    /// [`reshape`](Value::reshape) and [`slice`](Value::slice) and an axis
    /// that varies per run stays that way.
    pub fn dims(&self) -> Result<Vec<Dim>> {
        let shape = self.shape()?;
        let p = self.b.ptr.as_ptr();
        let mut dims = Vec::with_capacity(shape.len());
        for (axis, &size) in shape.iter().enumerate() {
            // SAFETY: a live builder; `read_name` passes a buffer of `cap` bytes.
            let symbol = read_name(|buf, cap, len| unsafe {
                sys::aion_builder_value_dim_symbol(p, self.id, axis, buf, cap, len)
            })?;
            dims.push(if symbol.is_empty() { Dim::Fixed(size) } else { Dim::Symbol(symbol) });
        }
        Ok(dims)
    }

    pub fn dtype(&self) -> Result<DType> {
        self.b.check()?;
        let mut d = sys::AionDType(0);
        // SAFETY: a live builder; `d` a valid out-parameter.
        check(unsafe { sys::aion_builder_value_dtype(self.b.ptr.as_ptr(), self.id, &mut d) })?;
        DType::from_c(d).ok_or_else(|| Error::new(Status::Unsupported, "dtype", "a dtype this crate does not know"))
    }
}

/// A shape for a view operation: sizes, plus the symbols of its dynamic axes,
/// kept alive for the call.
pub(crate) struct ViewDims {
    sizes: Vec<usize>,
    _names: Vec<Option<CString>>,
    symbols: Vec<*const c_char>,
}

impl ViewDims {
    fn symbols(&self) -> *const *const c_char {
        if self.symbols.iter().all(|p| p.is_null()) { std::ptr::null() } else { self.symbols.as_ptr() }
    }
}

impl Builder {
    /// Sizes for `dims`, a symbol at the size it was declared with.
    fn view_dims(&self, call: &str, dims: Vec<Dim>) -> Option<ViewDims> {
        let mut sizes = Vec::with_capacity(dims.len());
        let mut names = Vec::with_capacity(dims.len());
        for d in dims {
            match d {
                Dim::Fixed(n) => {
                    sizes.push(n);
                    names.push(None);
                }
                Dim::Symbol(s) => {
                    let c = self.c_str(call, &s)?;
                    let mut size = 0;
                    // SAFETY: a live builder, a NUL-terminated name.
                    if !self.ok(unsafe { sys::aion_builder_symbol_size(self.ptr.as_ptr(), c.as_ptr(), &mut size) }) {
                        return None;
                    }
                    sizes.push(size);
                    names.push(Some(c));
                }
            }
        }
        let symbols = names.iter().map(|n| n.as_ref().map_or(std::ptr::null(), |c| c.as_ptr())).collect();
        Some(ViewDims { sizes, _names: names, symbols })
    }
}

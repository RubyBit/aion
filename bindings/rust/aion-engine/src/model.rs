// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

use crate::context::Context;
use crate::error::{Error, Result, Status, check};
use crate::session::Session;
use crate::tensor::DType;
use aion_engine_sys as sys;
use std::ptr::NonNull;
use std::sync::Arc;

/// Where a model runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum Device {
    #[default]
    Cpu,
    /// The context's GPU at this index, in the order
    /// [`ContextBuilder::gpu`](crate::ContextBuilder::gpu) registered them.
    #[cfg(feature = "gpu")]
    Gpu(u32),
}

/// Growth on demand, for a model's sequence caches or a session's state input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Growable {
    /// Tokens the cache starts with.
    pub initial_tokens: u64,
    /// Tokens it may grow to.
    pub max_tokens: u64,
    /// Each growth multiplies the capacity by `growth_numerator / growth_denominator`.
    pub growth_numerator: u64,
    pub growth_denominator: u64,
}

/// How a load sizes the model's sequence caches (KV caches and the like) whose
/// capacity the model leaves open.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CacheCapacity {
    /// Left to the caller: bind them, or give a session a
    /// [`StatePolicy`](crate::StatePolicy).
    #[default]
    Unset,
    /// This many tokens, allocated up front.
    Fixed(u64),
    /// Growing on demand.
    Growable(Growable),
}

/// How to load a model. Build it with `..Default::default()` for the fields you
/// leave alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LoadOptions {
    pub device: Device,
    /// Allocate and zero the inputs a session leaves unbound. Default true.
    pub auto_init_inputs: bool,
    /// Feed the inputs the model declares as positions (cache write index,
    /// visible end, positions) from the session's position, and advance it each
    /// run. Default true.
    pub auto_positions: bool,
    pub sequence_caches: CacheCapacity,
    /// The most memory the model's compiled programs may keep for input shapes
    /// it has run at; the least recently used go first. `None`: aion's default, 64 MiB.
    pub plan_cache_budget_bytes: Option<u64>,
}

impl Default for LoadOptions {
    fn default() -> LoadOptions {
        LoadOptions {
            device: Device::Cpu,
            auto_init_inputs: true,
            auto_positions: true,
            sequence_caches: CacheCapacity::Unset,
            plan_cache_budget_bytes: None,
        }
    }
}

impl Device {
    pub(crate) fn to_c(self) -> (sys::AionDeviceKind, u32) {
        match self {
            Device::Cpu => (sys::AionDeviceKind::AION_DEVICE_CPU, 0),
            #[cfg(feature = "gpu")]
            Device::Gpu(i) => (sys::AionDeviceKind::AION_DEVICE_GPU, i),
        }
    }
}

impl LoadOptions {
    pub(crate) fn to_c(self) -> sys::AionLoadModelOptions {
        let (kind, device_index) = self.device.to_c();
        let device_kind = kind.0;
        let mut c = sys::AionLoadModelOptions {
            device_kind,
            device_index,
            auto_init_inputs: self.auto_init_inputs.into(),
            auto_positions: self.auto_positions.into(),
            _pad: [0; 6],
            cache_capacity_tokens: 0,
            cache_growable: 0,
            _pad1: [0; 7],
            cache_initial_capacity_tokens: 0,
            cache_growth_numerator: 0,
            cache_growth_denominator: 0,
            plan_cache_budget_bytes: self.plan_cache_budget_bytes.unwrap_or(0),
        };
        match self.sequence_caches {
            CacheCapacity::Unset => {}
            CacheCapacity::Fixed(tokens) => c.cache_capacity_tokens = tokens,
            CacheCapacity::Growable(g) => {
                c.cache_capacity_tokens = g.max_tokens;
                c.cache_growable = 1;
                c.cache_initial_capacity_tokens = g.initial_tokens;
                c.cache_growth_numerator = g.growth_numerator;
                c.cache_growth_denominator = g.growth_denominator;
            }
        }
        c
    }
}

/// The length of one axis of a model's input or output.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Axis {
    Fixed(usize),
    /// Differs from run to run: a name whose size a run's inputs give, or for an output
    /// a formula over those names, such as `(T + 1) // 2`.
    Free(String),
}

/// One of a model's inputs or outputs.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct TensorInfo {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<Axis>,
    /// For an output: recurrent state (a KV cache, a stream's carry) that each
    /// run writes back into one of the inputs, which a caller rarely reads.
    /// Always false for an input.
    pub state: bool,
}

/// A loaded model: its weights and the programs compiled for the input shapes
/// it has run at. Requests run on its [`Session`]s, which share all of that.
///
/// Cheap to clone: clones share one model. Usable from any number of threads
/// at once.
#[derive(Clone)]
pub struct Model {
    inner: Arc<Inner>,
}

struct Inner {
    ptr: NonNull<sys::AionModel>,
    ctx: Context,
    inputs: Vec<TensorInfo>,
    outputs: Vec<TensorInfo>,
}

// SAFETY: aion serializes model calls behind the context's lock.
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

impl Drop for Inner {
    fn drop(&mut self) {
        // SAFETY: the last reference; aion keeps the model alive for its sessions.
        unsafe { sys::aion_model_destroy(self.ptr.as_ptr()) }
    }
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model").field("inputs", &self.inner.inputs).field("outputs", &self.inner.outputs).finish()
    }
}

type RankOf = unsafe extern "C" fn(*const sys::AionModel, usize, *mut usize) -> sys::AionStatus;
type DimsOf = unsafe extern "C" fn(*const sys::AionModel, usize, *mut sys::AionDim, usize) -> sys::AionStatus;

/// The shape of input or output `index`, whichever the two functions read.
fn shape(model: NonNull<sys::AionModel>, index: usize, rank_of: RankOf, dims_of: DimsOf) -> Result<Vec<Axis>> {
    let m = model.as_ptr();
    let mut rank = 0;
    // SAFETY (all calls below): a live model and its own lengths; `dims` holds `rank` of
    // them; `read_name` passes `cap` bytes.
    check(unsafe { rank_of(m, index, &mut rank) })?;
    let mut dims = vec![sys::AionDim { size: 0, formula: 0 }; rank];
    check(unsafe { dims_of(m, index, dims.as_mut_ptr(), rank) })?;
    dims.into_iter()
        .map(|d| match d.formula {
            0 => Ok(Axis::Fixed(d.size)),
            _ => read_name(|buf, cap, len| unsafe { sys::aion_model_dim_text(m, d, buf, cap, len) }).map(Axis::Free),
        })
        .collect()
}

impl Model {
    pub(crate) fn new(ctx: Context, ptr: *mut sys::AionModel) -> Result<Model> {
        const CALL: &str = "load";
        let ptr = NonNull::new(ptr).ok_or_else(|| Error::new(Status::Internal, CALL, "no model returned"))?;
        let mut inner = Inner { ptr, ctx, inputs: Vec::new(), outputs: Vec::new() };
        let m = ptr.as_ptr();
        // SAFETY (all calls below): a live model; indexes below its counts;
        // valid out-parameters.
        for i in 0..unsafe { sys::aion_model_input_count(m) } {
            let name = read_name(|buf, cap, len| unsafe { sys::aion_model_input_name(m, i, buf, cap, len) })?;
            let mut dtype = sys::AionDType(0);
            check(unsafe { sys::aion_model_input_dtype(m, i, &mut dtype) })?;
            let shape = shape(ptr, i, sys::aion_model_input_rank, sys::aion_model_input_dims)?;
            inner.inputs.push(TensorInfo { name, dtype: known(dtype)?, shape, state: false });
        }
        for i in 0..unsafe { sys::aion_model_output_count(m) } {
            let name = read_name(|buf, cap, len| unsafe { sys::aion_model_output_name(m, i, buf, cap, len) })?;
            let mut dtype = sys::AionDType(0);
            let mut state = 0u8;
            check(unsafe { sys::aion_model_output_dtype(m, i, &mut dtype) })?;
            check(unsafe { sys::aion_model_output_is_state(m, i, &mut state) })?;
            let shape = shape(ptr, i, sys::aion_model_output_rank, sys::aion_model_output_dims)?;
            inner.outputs.push(TensorInfo { name, dtype: known(dtype)?, shape, state: state != 0 });
        }
        Ok(Model { inner: Arc::new(inner) })
    }

    /// A new request: no inputs bound, zeroed state, position 0.
    pub fn session(&self) -> Result<Session> {
        let mut out = std::ptr::null_mut();
        // SAFETY: a live model; `out` a valid out-parameter.
        let status = unsafe { sys::aion_session_create(self.as_ptr(), &mut out) };
        crate::error::check(status)?;
        Session::new(self.clone(), out)
    }

    pub fn inputs(&self) -> &[TensorInfo] {
        &self.inner.inputs
    }

    pub fn outputs(&self) -> &[TensorInfo] {
        &self.inner.outputs
    }

    pub fn context(&self) -> &Context {
        &self.inner.ctx
    }

    pub(crate) fn as_ptr(&self) -> *mut sys::AionModel {
        self.inner.ptr.as_ptr()
    }
}

fn known(dtype: sys::AionDType) -> Result<DType> {
    DType::from_c(dtype).ok_or_else(|| Error::new(Status::Unsupported, "load", "a dtype this crate does not know"))
}

pub(crate) fn read_name(get: impl Fn(*mut std::ffi::c_char, usize, *mut usize) -> sys::AionStatus) -> Result<String> {
    let mut len = 0usize;
    check(get(std::ptr::null_mut(), 0, &mut len))?;
    let mut buf = vec![0u8; len + 1];
    check(get(buf.as_mut_ptr().cast(), buf.len(), &mut len))?;
    buf.truncate(len);
    String::from_utf8(buf).map_err(|_| Error::new(Status::Internal, "load", "a name that is not UTF-8"))
}

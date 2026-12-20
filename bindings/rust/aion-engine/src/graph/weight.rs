// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

use crate::error::{Error, Result};
use crate::input::MAX_RANK;
use crate::tensor::{DType, Element};
use aion_engine_sys as sys;
use std::any::Any;
use std::ffi::c_void;
use std::sync::{Arc, Weak};

/// A weight's memory and shape, for [`Builder::param`](super::Builder::param).
///
/// A weight owns its memory: a `Vec`, an `Arc<[T]>`, a memory-mapped file. aion
/// reads it in place when it already is what the weight stores (its element
/// type, row-major, aligned) and converts it in one copy otherwise. Memory read
/// in place stays alive for as long as the builder or any model compiled from it
/// needs it, then is dropped, on whichever thread lets go last.
///
/// A `Weight` is a handle: a clone is the same weight, so binding it twice into
/// one builder gives one weight. That is how a layer called twice reads one
/// weight, and how an output head is tied to its embedding table:
///
/// ```
/// # use aion_engine::graph::Weight;
/// # use aion_engine::DType;
/// let w = Weight::new(&[2, 3], vec![0.5f32; 6])?;
/// let q = Weight::new(&[64, 64], vec![0.0f32; 64 * 64])?.stored_as(DType::Q8_0);
/// let tied = w.clone(); // the same weight as `w`
/// # Ok::<(), aion_engine::Error>(())
/// ```
///
/// Stored as another dtype, a clone is a different weight: the builder holds
/// one stored copy per dtype.
#[derive(Clone)]
pub struct Weight {
    data: Arc<Data>,
    stored_as: Option<DType>,
}

/// A weight's memory, shared by its clones.
pub(super) struct Data {
    _owner: Box<dyn Any + Send + Sync>,
    /// Into `_owner`'s memory, which does not move: the owner is boxed before
    /// it is read, and only dropped after.
    ptr: *const c_void,
    dtype: sys::DLDataType,
    rank: usize,
    shape: [i64; MAX_RANK],
}

// SAFETY: `ptr` points into `_owner`, which is `Send + Sync`, and nothing writes
// through it.
unsafe impl Send for Data {}
unsafe impl Sync for Data {}

impl std::fmt::Debug for Weight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Weight").field("shape", &self.shape()).field("stored_as", &self.stored_as).finish()
    }
}

impl Weight {
    /// `data`, row-major, as a weight of `shape`. Stored as `T`'s dtype unless
    /// [`stored_as`](Weight::stored_as) says otherwise.
    pub fn new<T: Element, O: AsRef<[T]> + Send + Sync + 'static>(shape: &[usize], data: O) -> Result<Weight> {
        const CALL: &str = "Weight::new";
        let owner = Box::new(data);
        let elems: &[T] = (*owner).as_ref();
        let (ptr, len) = (elems.as_ptr(), elems.len());
        let n = count(CALL, shape)?;
        if n != len {
            return Err(Error::invalid(CALL, format!("shape {shape:?} holds {n} elements, the data {len}")));
        }
        Weight::from_parts(CALL, owner, ptr.cast(), T::DL, shape)
    }

    /// The `T` elements at byte `offset` of `bytes`, row-major, as a weight of
    /// `shape`: how a weight is read out of a memory-mapped checkpoint, where
    /// every tensor shares one mapping. The bytes need not be aligned to `T`.
    pub fn from_bytes<T: Element, O: AsRef<[u8]> + Send + Sync + 'static>(
        shape: &[usize],
        bytes: Arc<O>,
        offset: usize,
    ) -> Result<Weight> {
        const CALL: &str = "Weight::from_bytes";
        let all: &[u8] = (*bytes).as_ref();
        let len = count(CALL, shape)?
            .checked_mul(size_of::<T>())
            .ok_or_else(|| Error::invalid(CALL, format!("shape {shape:?} overflows")))?;
        let Some(data) = offset.checked_add(len).and_then(|end| all.get(offset..end)) else {
            return Err(Error::invalid(CALL, format!("{len} bytes at offset {offset}, but there are {}", all.len())));
        };
        let data = data.as_ptr().cast();
        Weight::from_parts(CALL, Box::new(bytes), data, T::DL, shape)
    }

    /// This weight, stored as `dtype`: a narrower float (`F16`), or a quantized
    /// format (`Q8_0`, `Q4_0`), which is blocked along the axis the operation
    /// reading it contracts.
    pub fn stored_as(mut self, dtype: DType) -> Weight {
        self.stored_as = Some(dtype);
        self
    }

    pub fn shape(&self) -> Vec<usize> {
        self.data.shape[..self.data.rank].iter().map(|&d| d as usize).collect()
    }

    /// What identifies the weight in a builder: its memory and how it is stored.
    /// The builder keeps a [`Weak`] to the memory with it, so the address is not
    /// reused for other memory while the key is held.
    pub(super) fn key(&self) -> super::WeightKey {
        (Arc::as_ptr(&self.data) as usize, self.stored_as)
    }

    pub(super) fn downgrade(&self) -> Weak<Data> {
        Arc::downgrade(&self.data)
    }

    fn from_parts(
        call: &str,
        owner: Box<dyn Any + Send + Sync>,
        ptr: *const c_void,
        dtype: sys::DLDataType,
        dims: &[usize],
    ) -> Result<Weight> {
        if dims.len() > MAX_RANK {
            return Err(Error::invalid(call, format!("rank {}; aion takes at most {MAX_RANK}", dims.len())));
        }
        let mut shape = [0i64; MAX_RANK];
        for (s, &d) in shape.iter_mut().zip(dims) {
            *s = d as i64;
        }
        Ok(Weight { data: Arc::new(Data { _owner: owner, ptr, dtype, rank: dims.len(), shape }), stored_as: None })
    }

    /// Hand the weight to the builder `b` as `name`. aion holds the memory once
    /// this succeeds and lets go when done; on failure nothing is kept.
    pub(super) fn bind(self, b: *mut sys::AionBuilder, name: &std::ffi::CStr, out: &mut u32) -> sys::AionStatus {
        let stored = self.stored_as.map(DType::to_c);
        let data = self.data;
        let managed = Box::into_raw(Box::new(Managed {
            dl: sys::DLManagedTensorVersioned {
                version: sys::DLPackVersion { major: 1, minor: 3 },
                manager_ctx: std::ptr::null_mut(),
                deleter: Some(release),
                flags: READ_ONLY,
                dl_tensor: sys::DLTensor {
                    data: data.ptr.cast_mut(),
                    device: sys::DLDevice { device_type: sys::DLDeviceType::kDLCPU, device_id: 0 },
                    ndim: data.rank as i32,
                    dtype: data.dtype,
                    shape: std::ptr::null_mut(),
                    strides: std::ptr::null_mut(),
                    byte_offset: 0,
                },
            },
            shape: data.shape,
            _data: data,
        }));
        // SAFETY: `managed` is a live allocation this function owns until aion
        // takes it. The view points into it (its shape) and into the memory it
        // holds (the data), so both live as long as the view.
        unsafe {
            (*managed).dl.manager_ctx = managed.cast();
            (*managed).dl.dl_tensor.shape = (*managed).shape.as_mut_ptr();
            let dtype = stored.as_ref().map_or(std::ptr::null(), |d| d as *const sys::AionDType);
            let status = sys::aion_builder_param(b, &raw mut (*managed).dl, dtype, name.as_ptr(), out);
            if status != sys::AionStatus::AION_OK {
                // A failed bind leaves the view with the caller.
                drop(Box::from_raw(managed));
            }
            status
        }
    }
}

/// DLPack's read-only flag: aion never writes a weight.
const READ_ONLY: u64 = 1;

/// A weight's DLPack view, with what keeps its memory alive.
struct Managed {
    dl: sys::DLManagedTensorVersioned,
    shape: [i64; MAX_RANK],
    _data: Arc<Data>,
}

/// The view's deleter, which aion calls once nothing needs the memory.
unsafe extern "C" fn release(view: *mut sys::DLManagedTensorVersioned) {
    // SAFETY: `manager_ctx` is the `Managed` box `bind` leaked, and aion calls
    // this once.
    unsafe { drop(Box::from_raw((*view).manager_ctx.cast::<Managed>())) }
}

fn count(call: &str, shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| Error::invalid(call, format!("shape {shape:?} overflows")))
}

/// An `ndarray` array, in its own shape. Its memory is kept when it is
/// row-major and copied into that order otherwise.
#[cfg(feature = "ndarray")]
impl<T: Element, D: ndarray::Dimension> TryFrom<ndarray::Array<T, D>> for Weight {
    type Error = Error;

    fn try_from(array: ndarray::Array<T, D>) -> Result<Weight> {
        let shape = array.shape().to_vec();
        let n = array.len();
        let data = if array.is_standard_layout() {
            // An owned array sliced in place keeps its whole buffer.
            match array.into_raw_vec_and_offset() {
                (data, Some(0)) if data.len() == n => data,
                (data, offset) => {
                    let start = offset.unwrap_or(0);
                    data[start..start + n].to_vec()
                }
            }
        } else {
            array.iter().copied().collect()
        };
        Weight::new(&shape, data)
    }
}

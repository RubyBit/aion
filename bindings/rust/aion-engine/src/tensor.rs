// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

use crate::context::Context;
use crate::error::{Error, Result, Status, check};
use aion_engine_sys as sys;
use std::marker::PhantomData;
use std::ptr::NonNull;

/// A tensor's element type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DType {
    F32,
    F16,
    I8,
    I32,
    /// Blocks of 32 4-bit values with an f16 scale. Weights only: models hold
    /// them, inputs and outputs never are.
    Q4_0,
    /// Blocks of 32 8-bit values with an f16 scale. Weights only.
    Q8_0,
}

impl DType {
    pub(crate) fn from_c(d: sys::AionDType) -> Option<DType> {
        Some(match d {
            sys::AionDType::AION_DTYPE_F32 => DType::F32,
            sys::AionDType::AION_DTYPE_F16 => DType::F16,
            sys::AionDType::AION_DTYPE_I8 => DType::I8,
            sys::AionDType::AION_DTYPE_I32 => DType::I32,
            sys::AionDType::AION_DTYPE_Q4_0 => DType::Q4_0,
            sys::AionDType::AION_DTYPE_Q8_0 => DType::Q8_0,
            _ => return None,
        })
    }

    pub(crate) fn to_c(self) -> sys::AionDType {
        match self {
            DType::F32 => sys::AionDType::AION_DTYPE_F32,
            DType::F16 => sys::AionDType::AION_DTYPE_F16,
            DType::I8 => sys::AionDType::AION_DTYPE_I8,
            DType::I32 => sys::AionDType::AION_DTYPE_I32,
            DType::Q4_0 => sys::AionDType::AION_DTYPE_Q4_0,
            DType::Q8_0 => sys::AionDType::AION_DTYPE_Q8_0,
        }
    }

    pub fn is_quantized(self) -> bool {
        matches!(self, DType::Q4_0 | DType::Q8_0)
    }
}

pub(crate) mod sealed {
    pub trait Sealed {}
}

/// A Rust type inputs are given in and outputs read out as.
///
/// Floats convert among themselves (rounding to nearest even when narrowing)
/// and integers among themselves (a value the narrower type cannot hold is an
/// error); the two never mix. `T::STORED_AS` is the dtype that holds `T`
/// without converting: f64 and bf16 convert to f32, i64 to i32.
pub trait Element: sealed::Sealed + Copy + Send + Sync + 'static {
    /// The dtype these elements are stored as.
    const STORED_AS: DType;
    #[doc(hidden)]
    const DL: sys::DLDataType;
    /// Whether a `STORED_AS` tensor holds exactly these values, so
    /// [`Tensor::view`] can show them without converting.
    #[doc(hidden)]
    const EXACT: bool;
}

const DL_INT: u8 = 0;
const DL_FLOAT: u8 = 2;
#[cfg(feature = "half")]
const DL_BFLOAT: u8 = 4;

macro_rules! element {
    ($t:ty, $code:expr, $stored:ident, $exact:expr) => {
        impl sealed::Sealed for $t {}
        impl Element for $t {
            const STORED_AS: DType = DType::$stored;
            const DL: sys::DLDataType = sys::DLDataType { code: $code, bits: (8 * size_of::<$t>()) as u8, lanes: 1 };
            const EXACT: bool = $exact;
        }
    };
}

element!(f32, DL_FLOAT, F32, true);
element!(f64, DL_FLOAT, F32, false);
element!(i32, DL_INT, I32, true);
element!(i64, DL_INT, I32, false);
element!(i8, DL_INT, I8, true);
#[cfg(feature = "half")]
element!(half::f16, DL_FLOAT, F16, true);
#[cfg(feature = "half")]
element!(half::bf16, DL_BFLOAT, F32, false);

/// A run's output: a snapshot in host memory that later runs leave unchanged.
/// Read-only, so it can be shared between threads.
pub struct Tensor {
    ptr: NonNull<sys::AionTensor>,
    ctx: Context,
    dtype: DType,
    shape: Box<[usize]>,
}

// SAFETY: aion serializes tensor calls behind the context's lock, and this type
// only reads.
unsafe impl Send for Tensor {}
unsafe impl Sync for Tensor {}

impl Drop for Tensor {
    fn drop(&mut self) {
        // SAFETY: owned.
        unsafe { sys::aion_tensor_destroy(self.ptr.as_ptr()) }
    }
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tensor").field("dtype", &self.dtype).field("shape", &self.shape).finish()
    }
}

impl Tensor {
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// A copy of the elements, converted to `T`.
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        let n = self.len();
        let mut out: Vec<T> = Vec::with_capacity(n);
        let mut shape = dl_shape(&self.shape);
        let view = dl_tensor(out.as_mut_ptr().cast(), &mut shape, T::DL);
        // SAFETY: `view` describes `out`'s `n` reserved elements, which the call
        // fills on success.
        let status = unsafe { sys::aion_tensor_read(self.ptr.as_ptr(), &view) };
        check(status)?;
        // SAFETY: initialized by the read above.
        unsafe { out.set_len(n) };
        Ok(out)
    }

    /// The elements as they are, without copying. `T` must be the tensor's own
    /// dtype (`f32` for F32, `i32` for I32, `i8` for I8, `half::f16` for F16).
    /// The view keeps them alive after the tensor is dropped, and is itself an
    /// [`Input`](crate::Input), to feed an output to a run.
    pub fn view<T: Element>(&self) -> Result<View<T>> {
        const CALL: &str = "view";
        if !(T::EXACT && T::STORED_AS == self.dtype) {
            return Err(Error::invalid(
                CALL,
                format!("the tensor is {:?}, not {}", self.dtype, std::any::type_name::<T>()),
            ));
        }
        let mut out = std::ptr::null_mut();
        // SAFETY: a live tensor; `out` a valid out-parameter.
        let status = unsafe { sys::aion_tensor_to_dlpack(self.ptr.as_ptr(), &mut out) };
        check(status)?;
        let managed = NonNull::new(out).ok_or_else(|| Error::new(Status::Internal, CALL, "no export returned"))?;
        let view =
            View::<T> { managed, len: self.len(), shape: self.shape.clone(), _ctx: self.ctx.clone(), _t: PhantomData };
        if view.as_ptr().align_offset(align_of::<T>()) != 0 {
            return Err(Error::new(Status::Internal, CALL, "the export is not aligned to its element"));
        }
        Ok(view)
    }

    /// Take ownership of a tensor aion returned.
    pub(crate) fn from_raw(ctx: Context, ptr: *mut sys::AionTensor, call: &str) -> Result<Tensor> {
        let ptr = NonNull::new(ptr).ok_or_else(|| Error::new(Status::Internal, call, "no tensor returned"))?;
        // SAFETY: a live tensor aion just handed over.
        let (dtype, rank) = unsafe { (sys::aion_tensor_dtype(ptr.as_ptr()), sys::aion_tensor_rank(ptr.as_ptr())) };
        let mut shape = vec![0usize; rank].into_boxed_slice();
        // SAFETY: `shape` holds `rank` dims.
        let status = unsafe { sys::aion_tensor_shape(ptr.as_ptr(), shape.as_mut_ptr(), rank) };
        // Own it first, so an error below still frees it.
        let dtype = DType::from_c(dtype);
        let t = Tensor { ptr, ctx, dtype: dtype.unwrap_or(DType::F32), shape };
        crate::error::check(status)?;
        if dtype.is_none() {
            return Err(Error::new(Status::Unsupported, call, "a tensor of a dtype this crate does not know"));
        }
        Ok(t)
    }
}

fn dl_shape(shape: &[usize]) -> Vec<i64> {
    shape.iter().map(|&d| d as i64).collect()
}

/// A row-major host view of `data` (strides NULL means row-major to aion).
fn dl_tensor(data: *mut std::ffi::c_void, shape: &mut [i64], dtype: sys::DLDataType) -> sys::DLTensor {
    sys::DLTensor {
        data,
        device: sys::DLDevice { device_type: sys::DLDeviceType::kDLCPU, device_id: 0 },
        ndim: shape.len() as i32,
        dtype,
        shape: shape.as_mut_ptr(),
        strides: std::ptr::null_mut(),
        byte_offset: 0,
    }
}

/// A tensor's elements, read in place. Derefs to `[T]`; independent of the
/// tensor, which may be dropped meanwhile.
pub struct View<T> {
    managed: NonNull<sys::DLManagedTensorVersioned>,
    len: usize,
    shape: Box<[usize]>,
    _ctx: Context,
    _t: PhantomData<T>,
}

// SAFETY: read-only memory that aion leaves unchanged until the deleter runs,
// which may be called from any thread.
unsafe impl<T: Send + Sync> Send for View<T> {}
unsafe impl<T: Send + Sync> Sync for View<T> {}

impl<T> View<T> {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub(crate) fn as_ptr(&self) -> *const T {
        // SAFETY: a live export.
        let dl = unsafe { &self.managed.as_ref().dl_tensor };
        dl.data.cast::<u8>().wrapping_add(dl.byte_offset as usize).cast()
    }
}

impl<T> std::ops::Deref for View<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: the export holds `len` aligned, initialized `T`s (checked in
        // `Tensor::view`) that stay unchanged until it is dropped.
        unsafe { std::slice::from_raw_parts(self.as_ptr(), self.len) }
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for View<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("View").field("shape", &self.shape).field("data", &&**self).finish()
    }
}

impl<T> Drop for View<T> {
    fn drop(&mut self) {
        // SAFETY: called exactly once, here.
        unsafe {
            if let Some(delete) = self.managed.as_ref().deleter {
                delete(self.managed.as_ptr());
            }
        }
    }
}

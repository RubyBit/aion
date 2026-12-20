// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

use crate::error::{Error, Result};
use crate::tensor::{Element, View};
use aion_engine_sys as sys;
use std::ffi::c_void;
use std::marker::PhantomData;

pub(crate) const MAX_RANK: usize = sys::AION_MAX_RANK as usize;

/// Host memory a run reads, or `set_state` copies, during the call: the
/// elements and their shape. It borrows them for `'a` and holds nothing after.
///
/// aion reads them in place when they already are what the input stores (its
/// element type, row-major) and otherwise converts them in one copy. A run never
/// writes them, so any number of runs may read one `Input` at once.
///
/// ```
/// # use aion_engine::Input;
/// let tokens = [[1i32, 5, 9]];
/// let x = Input::array(&tokens); // shape [1, 3]
/// assert_eq!(x.shape(), &[1, 3]);
///
/// let audio = vec![0.0f32; 1600];
/// let chunk = Input::new(&[1600, 1], &audio)?;
/// # Ok::<(), aion_engine::Error>(())
/// ```
#[derive(Clone, Copy)]
pub struct Input<'a> {
    data: *const c_void,
    dtype: sys::DLDataType,
    rank: usize,
    shape: [i64; MAX_RANK],
    /// Per-axis steps in elements; `None` is row-major.
    strides: Option<[i64; MAX_RANK]>,
    _data: PhantomData<&'a [u8]>,
}

// SAFETY: a shared borrow of `Element`s, which are `Sync`; aion only reads it.
unsafe impl Send for Input<'_> {}
unsafe impl Sync for Input<'_> {}

impl std::fmt::Debug for Input<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Input").field("shape", &self.shape()).field("strided", &self.strides.is_some()).finish()
    }
}

impl<'a> Input<'a> {
    /// `data` as a row-major tensor of `shape`.
    pub fn new<T: Element>(shape: &[usize], data: &'a [T]) -> Result<Input<'a>> {
        const CALL: &str = "Input::new";
        let n = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
        match n {
            Some(n) if n == data.len() => {}
            Some(n) => {
                return Err(Error::invalid(
                    CALL,
                    format!("shape {shape:?} holds {n} elements, the data {}", data.len()),
                ));
            }
            None => return Err(Error::invalid(CALL, format!("shape {shape:?} overflows"))),
        }
        Input::from_parts(CALL, data.as_ptr().cast(), T::DL, shape.iter().map(|&d| d as i64), None)
    }

    /// A fixed-size array, of any rank up to 8, with the shape its type has: an
    /// element is shape `[]`, `[T; N]` is `[N]`, `[[T; M]; N]` is `[N, M]`.
    pub fn array<A: Array>(array: &'a A) -> Input<'a> {
        let mut shape = [0i64; MAX_RANK];
        let mut rank = 0;
        A::dims(&mut shape, &mut rank);
        Input { data: (array as *const A).cast(), dtype: A::Elem::DL, rank, shape, strides: None, _data: PhantomData }
    }

    /// The shape, in elements per axis.
    pub fn shape(&self) -> Vec<usize> {
        self.shape[..self.rank].iter().map(|&d| d as usize).collect()
    }

    fn from_parts(
        call: &str,
        data: *const c_void,
        dtype: sys::DLDataType,
        dims: impl ExactSizeIterator<Item = i64>,
        steps: Option<&mut dyn ExactSizeIterator<Item = i64>>,
    ) -> Result<Input<'a>> {
        let rank = dims.len();
        if rank > MAX_RANK {
            return Err(Error::invalid(call, format!("rank {rank}; aion takes at most {MAX_RANK}")));
        }
        let mut shape = [0i64; MAX_RANK];
        for (s, d) in shape.iter_mut().zip(dims) {
            *s = d;
        }
        let strides = steps.map(|steps| {
            let mut strides = [0i64; MAX_RANK];
            for (s, d) in strides.iter_mut().zip(steps) {
                *s = d;
            }
            strides
        });
        Ok(Input { data, dtype, rank, shape, strides, _data: PhantomData })
    }

    /// The view aion reads. It points into `self`, which must stay put for the
    /// call it is passed to.
    pub(crate) fn dl(&self) -> sys::DLTensor {
        sys::DLTensor {
            data: self.data.cast_mut(),
            device: sys::DLDevice { device_type: sys::DLDeviceType::kDLCPU, device_id: 0 },
            ndim: self.rank as i32,
            dtype: self.dtype,
            shape: self.shape.as_ptr().cast_mut(),
            strides: match &self.strides {
                Some(s) => s.as_ptr().cast_mut(),
                None => std::ptr::null_mut(),
            },
            byte_offset: 0,
        }
    }
}

/// A run's output, read in place, as the next run's input.
impl<'a, T: Element> From<&'a View<T>> for Input<'a> {
    fn from(view: &'a View<T>) -> Input<'a> {
        let mut shape = [0i64; MAX_RANK];
        for (s, &d) in shape.iter_mut().zip(view.shape()) {
            *s = d as i64;
        }
        // A view's rank is one aion produced, so it fits.
        Input {
            data: view.as_ptr().cast(),
            dtype: T::DL,
            rank: view.shape().len(),
            shape,
            strides: None,
            _data: PhantomData,
        }
    }
}

/// An `ndarray` array or view, of any layout: aion follows its strides.
#[cfg(feature = "ndarray")]
impl<'a, T, S, D> TryFrom<&'a ndarray::ArrayBase<S, D>> for Input<'a>
where
    T: Element,
    S: ndarray::Data<Elem = T>,
    D: ndarray::Dimension,
{
    type Error = Error;

    fn try_from(array: &'a ndarray::ArrayBase<S, D>) -> Result<Input<'a>> {
        let dims = array.shape().iter().map(|&d| d as i64);
        let mut steps = array.strides().iter().map(|&s| s as i64);
        Input::from_parts("Input::try_from", array.as_ptr().cast(), T::DL, dims, Some(&mut steps))
    }
}

/// A fixed-size array [`Input::array`] takes: an [`Element`], or `[A; N]` of
/// one. Its memory is row-major by construction.
pub trait Array: crate::tensor::sealed::Sealed {
    type Elem: Element;
    #[doc(hidden)]
    fn dims(shape: &mut [i64; MAX_RANK], rank: &mut usize);
}

impl<A: Array, const N: usize> crate::tensor::sealed::Sealed for [A; N] {}
impl<A: Array, const N: usize> Array for [A; N] {
    type Elem = A::Elem;
    fn dims(shape: &mut [i64; MAX_RANK], rank: &mut usize) {
        assert!(*rank < MAX_RANK, "aion takes at most {MAX_RANK} axes");
        shape[*rank] = N as i64;
        *rank += 1;
        A::dims(shape, rank);
    }
}

macro_rules! scalar_array {
    ($($t:ty),*) => {$(
        impl Array for $t {
            type Elem = $t;
            fn dims(_: &mut [i64; MAX_RANK], _: &mut usize) {}
        }
    )*};
}

scalar_array!(f32, f64, i32, i64, i8);
#[cfg(feature = "half")]
scalar_array!(half::f16, half::bf16);

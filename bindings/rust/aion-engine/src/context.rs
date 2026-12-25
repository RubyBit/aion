// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

use crate::error::{Error, Result, check};
use crate::model::{LoadOptions, Model};
use aion_engine_sys as sys;
use std::ffi::{CString, c_void};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Arc;

/// The CPU threads and GPUs that models run on.
///
/// Cheap to clone: clones share one context, which lives until the last clone
/// and every model, session and tensor made from it are dropped. Usable from
/// any number of threads at once.
#[derive(Clone)]
pub struct Context {
    inner: Arc<Inner>,
}

struct Inner {
    ptr: NonNull<sys::AionContext>,
}

// SAFETY: aion serializes every call on a context behind the context's lock.
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

impl Drop for Inner {
    fn drop(&mut self) {
        // SAFETY: the last reference: every model, session and tensor made from
        // this context holds a clone, so all of them are gone.
        unsafe { sys::aion_context_destroy(self.ptr.as_ptr()) }
    }
}

impl std::fmt::Debug for Context {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Context").finish_non_exhaustive()
    }
}

impl PartialEq for Context {
    fn eq(&self, other: &Context) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl Eq for Context {}

impl Context {
    /// A CPU-only context on `threads` threads (the calling thread included),
    /// one run at a time with all of them.
    pub fn cpu(threads: usize) -> Result<Context> {
        Context::builder().threads(threads).build()
    }

    pub fn builder() -> ContextBuilder {
        ContextBuilder {
            threads: None,
            lanes: 1,
            #[cfg(feature = "gpu")]
            gpus: Vec::new(),
        }
    }

    /// Load the `.aion` model at `path` (relative paths are against the current
    /// directory). Its sessions share its weights.
    pub fn load(&self, path: impl AsRef<Path>, options: LoadOptions) -> Result<Model> {
        const CALL: &str = "load";
        let path = std::path::absolute(path.as_ref()).map_err(|e| Error::invalid(CALL, e))?;
        let path = c_path(&path).ok_or_else(|| Error::invalid(CALL, "the path is not valid UTF-8 or holds a NUL"))?;
        let opts = options.to_c();
        let mut out = std::ptr::null_mut();
        // SAFETY: a live context, a NUL-terminated path, valid out-parameters.
        let status = unsafe { sys::aion_model_load_path_absolute(self.as_ptr(), path.as_ptr(), &opts, &mut out) };
        check(status)?;
        Model::new(self.clone(), out)
    }

    /// Load the `.aion` package that `bytes` holds: a `Vec<u8>`, a memory map, or a
    /// model built into the program (`include_bytes!`, a `&'static [u8]`).
    ///
    /// Bytes aligned to 64 are used in place, and dropped once the model and its
    /// sessions are; others are copied and dropped before this returns. Prefer
    /// [`load`](Context::load) for a model that is a file: it takes less memory.
    pub fn load_bytes<B>(&self, bytes: B, options: LoadOptions) -> Result<Model>
    where
        B: AsRef<[u8]> + Send + Sync + 'static,
    {
        unsafe extern "C" fn release<B>(owner: *mut c_void) {
            // SAFETY: the box leaked below, which aion gives back once.
            drop(unsafe { Box::from_raw(owner.cast::<B>()) });
        }
        // Boxed before it is read: moving a `B` may move the bytes it holds.
        let owner = Box::into_raw(Box::new(bytes));
        // SAFETY: just leaked, and shared until `release`.
        let data = unsafe { &*owner }.as_ref();
        let opts = options.to_c();
        let mut out = std::ptr::null_mut();
        // SAFETY: a live context; `data` lives until `release`, which aion calls exactly
        // once, from any thread, whether or not the call succeeds.
        let status = unsafe {
            sys::aion_model_load_bytes(
                self.as_ptr(),
                data.as_ptr(),
                data.len(),
                Some(release::<B>),
                owner.cast(),
                &opts,
                &mut out,
            )
        };
        check(status)?;
        Model::new(self.clone(), out)
    }

    pub(crate) fn as_ptr(&self) -> *mut sys::AionContext {
        self.inner.ptr.as_ptr()
    }
}

#[cfg(unix)]
pub(crate) fn c_path(path: &Path) -> Option<CString> {
    use std::os::unix::ffi::OsStrExt;
    CString::new(path.as_os_str().as_bytes()).ok()
}

#[cfg(not(unix))]
pub(crate) fn c_path(path: &Path) -> Option<CString> {
    CString::new(path.to_str()?).ok()
}

/// Builds a [`Context`].
#[derive(Debug, Clone)]
pub struct ContextBuilder {
    threads: Option<usize>,
    lanes: usize,
    #[cfg(feature = "gpu")]
    gpus: Vec<crate::gpu::GpuOptions>,
}

impl ContextBuilder {
    /// CPU threads, the calling thread included. Default: the machine's
    /// available parallelism.
    pub fn threads(mut self, threads: usize) -> ContextBuilder {
        self.threads = Some(threads);
        self
    }

    /// How many runs may execute on the CPU at once. The threads are split into
    /// that many groups and a run holds one (a run finding none free waits).
    /// Default 1: every run gets all the threads, the lowest latency for one
    /// request at a time. More lanes serve more requests per second, each a
    /// little slower. Capped at the thread count.
    pub fn lanes(mut self, lanes: usize) -> ContextBuilder {
        self.lanes = lanes;
        self
    }

    /// Register a GPU. The first is [`Device::Gpu(0)`](crate::Device::Gpu),
    /// the next `Gpu(1)`, and so on.
    #[cfg(feature = "gpu")]
    pub fn gpu(mut self, options: crate::gpu::GpuOptions) -> ContextBuilder {
        self.gpus.push(options);
        self
    }

    pub fn build(self) -> Result<Context> {
        const CALL: &str = "context";
        let threads = match self.threads {
            Some(n) => n,
            None => std::thread::available_parallelism().map_or(1, |n| n.get()),
        };
        if threads == 0 || self.lanes == 0 {
            return Err(Error::invalid(CALL, "threads and lanes must be at least 1"));
        }
        #[cfg(feature = "gpu")]
        let gpus: Vec<sys::AionGpuOptions> = {
            if !self.gpus.is_empty() {
                crate::gpu::link()?;
            }
            self.gpus.iter().map(|g| g.to_c()).collect()
        };
        #[cfg(not(feature = "gpu"))]
        let gpus: Vec<sys::AionGpuOptions> = Vec::new();
        let mut out = std::ptr::null_mut();
        // SAFETY: `gpus` holds `gpus.len()` option structs; `out` is a valid out-parameter.
        let status = unsafe { sys::aion_context_create(threads, self.lanes, gpus.as_ptr(), gpus.len(), &mut out) };
        check(status)?;
        let ptr = NonNull::new(out).ok_or_else(|| Error::new(crate::Status::Internal, CALL, "no context returned"))?;
        Ok(Context { inner: Arc::new(Inner { ptr }) })
    }
}

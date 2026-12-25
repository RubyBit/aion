// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

//! Run [aion](https://github.com/RubyBit/aion) models (`.aion` packages) on CPUs
//! and, with the `gpu` feature, GPUs.
//!
//! ```no_run
//! use aion_engine::{Context, Input, LoadOptions};
//!
//! # fn main() -> aion_engine::Result<()> {
//! let ctx = Context::cpu(8)?;
//! let model = ctx.load("model.aion", LoadOptions::default())?; // weights, shared
//! let mut session = model.session()?; // one request
//!
//! let x = [[1.0f32, 2.0, 3.0, 4.0]];
//! session.run(&[("x", Input::array(&x))])?;
//! let y = session.output("y")?;
//! println!("{:?}", &*y.view::<f32>()?);
//!
//! // Streaming: rewrite your buffer, run again; the session carries its state.
//! let chunk = vec![0.5f32; 4];
//! session.run(&[("x", Input::new(&[1, 4], &chunk)?)])?;
//! # Ok(())
//! # }
//! ```
//!
//! # Threads
//!
//! A [`Context`] and a [`Model`] are shared freely between threads. A
//! [`Session`] is one request: it moves between threads but runs one thing at
//! a time, and sessions of one model run in parallel, sharing its weights and
//! compiled programs. How many runs the CPU executes at once is the context's
//! [`lanes`](ContextBuilder::lanes). Calls block; from async code, run them on
//! a blocking thread (`tokio::task::spawn_blocking`, say).
//!
//! # Inputs, state and outputs
//!
//! A run borrows its [`Input`]s for the call and holds nothing after: they are
//! your memory, read in place when they already are what the model takes. An
//! input a run is not given is zeros. Recurrent state (KV caches, a stream's
//! carry) is the session's: it starts at zeros, or where
//! [`Session::set_state`] puts it, and each run carries it on. An output is a
//! [`Tensor`] that later runs leave alone; read it as a slice with
//! [`Tensor::view`] (no copy) or [`Tensor::to_vec`] (converted), and a view
//! is an input to the next run.
//!
//! # Building models
//!
//! [`graph::Builder`] builds a model in Rust, to compile and run at once or to
//! export as a `.aion` file any language loads.
//!
//! # Features
//!
//! - `gpu`: the GPU backend. wgpu-native is linked as a shared library, which
//!   ships next to the program (see the `aion-engine-sys` README).
//! - `half`: `half::f16` and `half::bf16` as elements.
//! - `ndarray`: `ndarray` arrays and views, of any layout, as inputs.

mod context;
mod error;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod graph;
mod input;
mod model;
pub mod nn;
mod session;
mod tensor;

pub use context::{Context, ContextBuilder};
pub use error::{Diagnostic, Error, Phase, Result, Status};
pub use input::{Array, Input};
pub use model::{Axis, CacheCapacity, Device, Growable, LoadOptions, Model, TensorInfo};
pub use session::{Session, StatePolicy};
pub use tensor::{DType, Element, Tensor, View};

/// The aion version this crate is built on: (major, minor, patch).
pub fn version() -> (u32, u32, u32) {
    use aion_engine_sys as sys;
    // SAFETY: no arguments.
    unsafe { (sys::aion_version_major(), sys::aion_version_minor(), sys::aion_version_patch()) }
}

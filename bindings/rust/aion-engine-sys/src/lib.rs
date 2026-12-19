// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
//! Raw bindings to aion's C ABI, `include/aion.h`. The safe API is the
//! `aion-engine` crate.
//!
//! `bindings.rs` is bindgen's output, checked in so that building needs no
//! libclang; `tests/bindings.rs` fails when it no longer matches the header, and
//! `AION_ENGINE_BLESS=1 cargo test --test bindings` regenerates it.
//!
//! With the `gpu` feature, the application's code calls [`aion_gpu_use_linked`]
//! once before asking for a GPU: that call is what links wgpu-native in.
#![no_std]
#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case, clippy::all)]

include!("bindings.rs");

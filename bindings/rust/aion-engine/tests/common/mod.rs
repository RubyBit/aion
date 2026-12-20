// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

//! Test models.

#![allow(dead_code)]

use aion_engine::graph::{Builder, Weight};
use aion_engine::{Context, DType};
use std::path::{Path, PathBuf};

/// An accumulator over `width` values:
/// `y = x @ diag(2)`, `state_out = state_in + y`, where state_out is written
/// back into state_in each run. Saved as `<dir>/accumulator.aion`.
pub fn accumulator(dir: &Path, width: usize) -> PathBuf {
    let path = dir.join("accumulator.aion");
    let ctx = Context::cpu(1).unwrap();
    let b = Builder::new(&ctx).unwrap();
    let mut diag = vec![0f32; width * width];
    for i in 0..width {
        diag[i * width + i] = 2.0;
    }
    let x = b.input("x", DType::F32, &[1, width]);
    let state_in = b.input("state_in", DType::F32, &[1, width]);
    let y = x.matmul(b.param("w", Weight::new(&[width, width], diag).unwrap()));
    b.output("y", y);
    b.state_output("state_out", state_in + y, state_in);
    b.export(&path).unwrap();
    path
}

/// A fresh directory under the target dir, unique to `name`.
pub fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

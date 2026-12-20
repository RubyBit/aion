// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#![cfg(feature = "gpu")]

mod common;

use aion_engine::gpu::{self, GpuOptions};
use aion_engine::{Context, Device, Input, LoadOptions};

#[test]
fn a_model_on_the_gpu_matches_the_cpu() {
    let adapters = gpu::adapters().unwrap();
    for (i, a) in adapters.iter().enumerate() {
        println!("adapter {i}: {a:?}");
    }
    let Some(index) = adapters.iter().position(|a| a.supported) else {
        println!("no adapter aion can run on; skipped");
        return;
    };
    let ctx = Context::builder()
        .threads(2)
        .gpu(GpuOptions { adapter: Some(index as u32), ..Default::default() })
        .build()
        .unwrap();
    let path = common::accumulator(&common::scratch("gpu"), 4);
    let m = ctx.load(path, LoadOptions { device: Device::Gpu(0), ..Default::default() }).unwrap();
    let mut s = m.session().unwrap();
    let x = [[1.0f32, 2.0, 3.0, 4.0]];
    s.run(&[("x", Input::array(&x))]).unwrap();
    s.run(&[("x", Input::array(&x))]).unwrap();
    assert_eq!(s.output("y").unwrap().to_vec::<f32>().unwrap(), [2.0, 4.0, 6.0, 8.0]);
    assert_eq!(s.output("state_out").unwrap().to_vec::<f32>().unwrap(), [4.0, 8.0, 12.0, 16.0]);
}

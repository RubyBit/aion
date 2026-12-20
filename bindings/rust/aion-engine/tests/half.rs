// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#![cfg(feature = "half")]

mod common;

use aion_engine::{Context, Input, LoadOptions};
use half::{bf16, f16};

#[test]
fn f16_and_bf16_convert_in_and_out() {
    let ctx = Context::cpu(1).unwrap();
    let path = common::accumulator(&common::scratch("half"), 2);
    let m = ctx.load(path, LoadOptions::default()).unwrap();
    let mut s = m.session().unwrap();

    let x = [[f16::from_f32(1.5), f16::from_f32(-2.0)]];
    s.run(&[("x", Input::array(&x))]).unwrap();
    let y = s.output("y").unwrap();
    assert_eq!(y.to_vec::<f32>().unwrap(), [3.0, -4.0]);
    assert_eq!(y.to_vec::<f16>().unwrap(), [f16::from_f32(3.0), f16::from_f32(-4.0)]);

    let x = [[bf16::from_f32(0.5), bf16::from_f32(4.0)]];
    s.run(&[("x", Input::array(&x))]).unwrap();
    assert_eq!(s.output("y").unwrap().to_vec::<bf16>().unwrap(), [bf16::from_f32(1.0), bf16::from_f32(8.0)]);
}

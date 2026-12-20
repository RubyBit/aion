// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

#![cfg(feature = "ndarray")]

mod common;

use aion_engine::{Context, Input, LoadOptions};
use ndarray::{Array2, s};

#[test]
fn ndarray_arrays_and_strided_views_are_inputs() {
    let ctx = Context::cpu(1).unwrap();
    let path = common::accumulator(&common::scratch("ndarray"), 2);
    let m = ctx.load(path, LoadOptions::default()).unwrap();
    let mut s = m.session().unwrap();

    let x = Array2::from_shape_vec((1, 2), vec![1.0f32, 2.0]).unwrap();
    s.run(&[("x", Input::try_from(&x).unwrap())]).unwrap();
    assert_eq!(s.output("y").unwrap().to_vec::<f32>().unwrap(), [2.0, 4.0]);

    // A column of a transposed matrix: strided, and f64, so converted.
    let m2 = Array2::from_shape_vec((2, 3), vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let t = m2.t(); // [3, 2]
    let row = t.slice(s![1..2, ..]); // [[2, 5]]
    s.run(&[("x", Input::try_from(&row).unwrap())]).unwrap();
    assert_eq!(s.output("y").unwrap().to_vec::<f32>().unwrap(), [4.0, 10.0]);
}

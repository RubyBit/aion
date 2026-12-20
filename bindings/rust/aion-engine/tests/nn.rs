// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

use aion_engine::graph::{Builder, Weight};
use aion_engine::nn::{Activation, Embedding, FeedForward, Layer, Linear, Residual, Sequential};
use aion_engine::{Context, DType, Device, Input};

fn w(shape: &[usize], data: Vec<f32>) -> Weight {
    Weight::new(shape, data).unwrap()
}

#[test]
fn layers_bind_under_their_path_and_weightless_ones_add_no_scope() {
    let ctx = Context::cpu(1).unwrap();
    let b = Builder::new(&ctx).unwrap();
    let x = b.input("x", DType::F32, &[1, 2]);
    let eye = || w(&[2, 2], vec![1.0, 0.0, 0.0, 1.0]);
    let head = Sequential::new()
        .push(Linear::new(eye()))
        .push(Activation::Relu)
        .push(Linear::new(eye()).named("out"))
        .named("head");
    let y = head.forward(x);
    let ffn = FeedForward::new(Linear::new(eye()), Linear::new(eye())).named("ffn");
    let y = ffn.forward(y);
    b.output("y", y);
    b.check().unwrap();
    // Unnamed children are named by position; a named one keeps its name; the
    // activation binds nothing and opens no `head/1` scope.
    for name in ["head/0/weight", "head/out/weight", "ffn/fc1/weight", "ffn/fc2/weight"] {
        assert!(b.has_param(name), "{name}");
    }
    assert!(!b.has_param("head/2/weight"));
}

#[test]
fn a_weight_given_to_two_layers_is_one_weight() {
    let ctx = Context::cpu(1).unwrap();
    let b = Builder::new(&ctx).unwrap();
    let ids = b.input("ids", DType::I32, &[1, 2]);
    let table = w(&[3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let h = Embedding::new(table.clone()).named("embed").forward(ids);
    // Tied: the head reads the embedding's table, under the embedding's name.
    let logits = Linear::new(table).named("lm_head").forward(h);
    b.output("logits", logits);
    b.check().unwrap();
    assert!(b.has_param("embed/weight"));
    assert!(!b.has_param("lm_head/weight"));

    let model = b.compile(Device::Cpu).unwrap();
    let mut s = model.session().unwrap();
    s.run(&[("ids", Input::array(&[[2i32, 0]]))]).unwrap();
    let got = s.output("logits").unwrap().to_vec::<f32>().unwrap();
    // rows [5, 6] and [1, 2], each dotted with every row of the table
    assert_eq!(got, [17.0, 39.0, 61.0, 5.0, 11.0, 17.0]);
}

#[test]
fn two_unnamed_layers_in_one_scope_are_refused_not_numbered() {
    let ctx = Context::cpu(1).unwrap();
    let b = Builder::new(&ctx).unwrap();
    let x = b.input("x", DType::F32, &[1, 2]);
    let a = Linear::new(w(&[2, 2], vec![1.0; 4]));
    let c = Linear::new(w(&[2, 2], vec![2.0; 4]));
    b.output("y", c.forward(a.forward(x)));
    let e = b.check().unwrap_err();
    assert!(e.to_string().contains(r#"two different weights are named "weight""#), "{e}");
    assert_eq!(e.diagnostic.map(|d| d.code), Some("WeightNameTaken"));
}

#[test]
fn a_layer_applied_twice_reads_one_weight_and_computes() {
    let ctx = Context::cpu(1).unwrap();
    let b = Builder::new(&ctx).unwrap();
    let x = b.input("x", DType::F32, &[1, 2]);
    // y = x + 0.5 * (x W^T + bias), applied twice
    let res = Residual::new(Linear::new(w(&[2, 2], vec![1.0, 2.0, 3.0, 4.0])).with_bias(w(&[2], vec![1.0, -1.0])))
        .scale(0.5)
        .named("res");
    let y = res.forward(res.forward(x));
    b.output("y", y);
    let model = b.compile(Device::Cpu).unwrap();
    let mut s = model.session().unwrap();
    s.run(&[("x", Input::array(&[[1.0f32, 1.0]]))]).unwrap();
    let got = s.output("y").unwrap().to_vec::<f32>().unwrap();
    let step = |v: [f32; 2]| {
        let p = [v[0] + 2.0 * v[1] + 1.0, 3.0 * v[0] + 4.0 * v[1] - 1.0];
        [v[0] + 0.5 * p[0], v[1] + 0.5 * p[1]]
    };
    assert_eq!(got, step(step([1.0, 1.0])));
}

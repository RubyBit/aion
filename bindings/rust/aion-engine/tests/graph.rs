// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

mod common;

use aion_engine::graph::{Builder, PadMode, Role, Weight};
use aion_engine::{CacheCapacity, Context, DType, Device, Input, LoadOptions, Model, Status};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

fn ctx() -> Context {
    Context::cpu(2).unwrap()
}

/// Run `model` once on `inputs` and read `output` as f32.
fn run(model: &Model, inputs: &[(&str, Input<'_>)], output: &str) -> (Vec<usize>, Vec<f32>) {
    let mut s = model.session().unwrap();
    s.run(inputs).unwrap();
    let t = s.output(output).unwrap();
    (t.shape().to_vec(), t.to_vec::<f32>().unwrap())
}

fn close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tol * y.abs().max(1.0), "{a:?} vs {b:?}");
    }
}

#[test]
fn a_graph_runs_and_knows_its_shapes_while_built() {
    let ctx = ctx();
    let b = Builder::new(&ctx).unwrap();
    let x = b.input("x", DType::F32, &[2, 4]);
    let w = b.param("w", Weight::new(&[4, 3], (0..12).map(|i| i as f32).collect::<Vec<_>>()).unwrap());
    let y = x.matmul(w);
    assert_eq!(y.shape().unwrap(), [2, 3]);
    assert_eq!(y.dtype().unwrap(), DType::F32);
    // f32 on either side of an operator, and the integer literals of a shape.
    let z = ((2.0 - y) * 0.5 + -y).reshape([3, 2]);
    assert_eq!(z.shape().unwrap(), [3, 2]);
    b.output("z", z);
    let model = b.compile(Device::Cpu).unwrap();

    let xs = [[1.0f32, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0]];
    let (shape, got) = run(&model, &[("x", Input::array(&xs))], "z");
    // y = [[0, 1, 2], [12, 14, 16]]; z = (2 - y) / 2 - y
    let want: Vec<f32> = [0.0f32, 1.0, 2.0, 12.0, 14.0, 16.0].iter().map(|y| (2.0 - y) * 0.5 - y).collect();
    assert_eq!(shape, [3, 2]);
    close(&got, &want, 1e-6);
}

#[test]
fn comparisons_select_and_the_math_ops_run_on_floats() {
    let ctx = ctx();
    let b = Builder::new(&ctx).unwrap();
    let a = b.input("a", DType::F32, &[2, 3]);
    let c = b.input("c", DType::F32, &[3]);
    let less = a.less(c);
    b.output("max", a.maximum(c));
    b.output("min", a.minimum(c));
    b.output("select", less.select(a, c));
    b.output("less", less.cast(DType::F32));
    b.output("math", a.abs().exp().sin() + a.cos());
    b.output("truncated", a.cast(DType::I32).cast(DType::F32));
    b.output("rounded", a.round());
    b.output("floored", a.floor());
    let model = b.compile(Device::Cpu).unwrap();

    let av = [[-1.5f32, 2.0, 3.0], [4.0, -5.0, 0.5]];
    let cv = [0.0f32, 2.0, -3.0];
    let mut s = model.session().unwrap();
    s.run(&[("a", Input::array(&av)), ("c", Input::array(&cv))]).unwrap();
    let read = |name: &str| s.output(name).unwrap().to_vec::<f32>().unwrap();
    let flat: Vec<f32> = av.iter().flatten().copied().collect();
    let each =
        |f: &dyn Fn(f32, f32) -> f32| -> Vec<f32> { flat.iter().enumerate().map(|(i, &x)| f(x, cv[i % 3])).collect() };
    assert_eq!(read("max"), each(&|x, y| x.max(y)));
    assert_eq!(read("min"), each(&|x, y| x.min(y)));
    assert_eq!(read("select"), each(&|x, y| if x < y { x } else { y }));
    assert_eq!(read("less"), each(&|x, y| if x < y { 1.0 } else { 0.0 }));
    close(&read("math"), &flat.iter().map(|x| x.abs().exp().sin() + x.cos()).collect::<Vec<_>>(), 1e-5);
    assert_eq!(read("truncated"), flat.iter().map(|x| x.trunc()).collect::<Vec<_>>());
    assert_eq!(read("rounded"), flat.iter().map(|x| x.round_ties_even()).collect::<Vec<_>>());
    assert_eq!(read("floored"), flat.iter().map(|x| x.floor()).collect::<Vec<_>>());
}

#[test]
fn permute_and_pad_move_elements_as_numpy_does() {
    let ctx = ctx();
    let b = Builder::new(&ctx).unwrap();
    let x = b.input("x", DType::F32, &[2, 3]);
    b.output("t", x.permute(&[1, 0]));
    b.output("swapped", x.transpose(-1, 0));
    b.output("zero", x.pad(&[1, 0], &[0, 2], PadMode::Zero));
    b.output("reflect", x.pad(&[0, 2], &[1, 1], PadMode::Reflect));
    let model = b.compile(Device::Cpu).unwrap();

    let xs = [[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]];
    let mut s = model.session().unwrap();
    s.run(&[("x", Input::array(&xs))]).unwrap();
    let read = |name: &str| {
        let t = s.output(name).unwrap();
        (t.shape().to_vec(), t.to_vec::<f32>().unwrap())
    };
    assert_eq!(read("t"), (vec![3, 2], vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]));
    assert_eq!(read("swapped"), read("t"));
    #[rustfmt::skip]
    let zero = vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 4.0, 5.0, 6.0, 0.0, 0.0];
    assert_eq!(read("zero"), (vec![3, 5], zero));
    // np.pad(x, ((0, 1), (2, 1)), mode="reflect")
    #[rustfmt::skip]
    let reflect = vec![
        3.0, 2.0, 1.0, 2.0, 3.0, 2.0,
        6.0, 5.0, 4.0, 5.0, 6.0, 5.0,
        3.0, 2.0, 1.0, 2.0, 3.0, 2.0,
    ];
    assert_eq!(read("reflect"), (vec![3, 6], reflect));
}

#[test]
fn scatter_writes_where_gather_reads() {
    let ctx = ctx();
    let b = Builder::new(&ctx).unwrap();
    let x = b.input("x", DType::F32, &[2, 3]);
    let i = b.input("i", DType::I32, &[2, 1]);
    let u = b.input("u", DType::F32, &[2, 1]);
    let y = x.scatter(i, u, 1, 1);
    b.output("y", y);
    b.output("back", y.gather(i, 1, 1));
    let model = b.compile(Device::Cpu).unwrap();

    let mut s = model.session().unwrap();
    let (xs, is, us) = ([[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]], [[2i32], [0]], [[30.0f32], [40.0]]);
    s.run(&[("x", Input::array(&xs)), ("i", Input::array(&is)), ("u", Input::array(&us))]).unwrap();
    let read = |name: &str| s.output(name).unwrap().to_vec::<f32>().unwrap();
    assert_eq!(read("y"), [1.0, 2.0, 30.0, 40.0, 5.0, 6.0]);
    assert_eq!(read("back"), [30.0, 40.0]);
}

#[test]
fn the_first_error_is_kept_and_compile_returns_it() {
    let ctx = ctx();
    let b = Builder::new(&ctx).unwrap();
    let x = b.input("x", DType::F32, &[2, 4]);
    let bad = x.reshape([3, 3]);
    // Later operations do nothing, and a different later mistake does not
    // replace the first.
    let later = (bad + x).softmax(-1).reshape([5]);
    b.output("y", later);
    let e = b.check().unwrap_err();
    assert_eq!(e.status, Status::InvalidArgument);
    assert!(e.message.starts_with("builder_op"), "{e}");
    assert_eq!(b.compile(Device::Cpu).unwrap_err(), e);
    assert_eq!(later.shape().unwrap_err(), e);
    assert_eq!(b.export(common::scratch("graph_error").join("m.aion")).unwrap_err(), e);
}

#[test]
fn a_value_from_another_builder_is_refused() {
    let ctx = ctx();
    let (a, b) = (Builder::new(&ctx).unwrap(), Builder::new(&ctx).unwrap());
    let x = a.input("x", DType::F32, &[4]);
    let y = b.input("y", DType::F32, &[4]);
    let _ = x + y;
    assert!(a.check().unwrap_err().message.contains("another builder"));
    assert!(b.check().is_ok());
}

#[test]
fn bad_strings_and_carries_are_errors_not_panics() {
    let ctx = ctx();
    let b = Builder::new(&ctx).unwrap();
    let x = b.input("x\0", DType::F32, &[1]);
    assert!(b.check().unwrap_err().message.contains("NUL"));
    let b = Builder::new(&ctx).unwrap();
    let x2 = b.input("x", DType::F32, &[1]);
    let _ = b.repeat([x2], 3, |[c]| [c]);
    let _ = b.while_loop([x2], 1, 3, |[c]| [c]);
    assert!(b.check().unwrap_err().message.contains("carry 1"), "{:?}", b.check());
    let _ = x;
}

#[test]
fn scopes_name_weights() {
    let ctx = ctx();
    let b = Builder::new(&ctx).unwrap();
    let one = || Weight::new(&[2], vec![1.0f32, 2.0]).unwrap();
    let w = b.scope("layers.0", || {
        b.scope("attn", || {
            assert_eq!(b.scope_path(), "layers.0/attn");
            b.param("weight", one())
        })
    });
    assert_eq!(w.name().unwrap(), "layers.0/attn/weight");
    assert!(b.has_param("layers.0/attn/weight"));
    assert!(!b.has_param("weight"));
    assert_eq!(b.scope_path(), "");
}

#[test]
fn two_weights_under_one_name_are_refused() {
    let ctx = ctx();
    let b = Builder::new(&ctx).unwrap();
    let one = || Weight::new(&[2], vec![1.0f32, 2.0]).unwrap();
    b.scope("block", || b.param("weight", one()));
    b.scope("block", || b.param("weight", one()));
    let e = b.check().unwrap_err();
    assert!(e.to_string().contains(r#"two different weights are named "block/weight""#), "{e}");
    assert_eq!(e.diagnostic.map(|d| d.code), Some("WeightNameTaken"));
}

/// Drops record that they happened.
struct Owned(Vec<f32>, Arc<AtomicBool>);

impl AsRef<[f32]> for Owned {
    fn as_ref(&self) -> &[f32] {
        &self.0
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        self.1.store(true, Ordering::SeqCst);
    }
}

#[test]
fn a_weight_read_in_place_lives_until_nothing_needs_it() {
    let ctx = ctx();
    let dropped = Arc::new(AtomicBool::new(false));
    let b = Builder::new(&ctx).unwrap();
    let x = b.input("x", DType::F32, &[1, 2]);
    let w = Weight::new(&[2, 2], Owned(vec![1.0, 2.0, 3.0, 4.0], dropped.clone())).unwrap();
    b.output("y", x.matmul(b.param("w", w)));
    let model = b.compile(Device::Cpu).unwrap();
    drop(b);
    assert!(!dropped.load(Ordering::SeqCst), "the model reads it");
    let (_, y) = run(&model, &[("x", Input::array(&[[1.0f32, 1.0]]))], "y");
    assert_eq!(y, [4.0, 6.0]);
    drop(model);
    assert!(dropped.load(Ordering::SeqCst));
}

#[test]
fn a_converted_weight_is_dropped_at_once() {
    let ctx = ctx();
    let dropped = Arc::new(AtomicBool::new(false));
    let b = Builder::new(&ctx).unwrap();
    let w = Weight::new(&[2, 2], Owned(vec![1.0, 2.0, 3.0, 4.0], dropped.clone())).unwrap();
    let _ = b.param("w", w.stored_as(DType::F16));
    b.check().unwrap();
    assert!(dropped.load(Ordering::SeqCst), "converted in one copy, the memory is no longer needed");
}

#[test]
fn a_weight_from_bytes_reads_at_any_offset() {
    let ctx = ctx();
    let values = [1.5f32, -2.0, 3.25, 4.0];
    // One byte in, so the f32s are misaligned and get converted.
    let mut bytes = vec![0xAAu8];
    for v in values {
        bytes.extend(v.to_le_bytes());
    }
    let bytes = Arc::new(bytes);
    let b = Builder::new(&ctx).unwrap();
    let x = b.input("x", DType::F32, &[1, 4]);
    let w = Weight::from_bytes::<f32, _>(&[4, 1], bytes.clone(), 1).unwrap();
    b.output("y", x.matmul(b.param("w", w)));
    let model = b.compile(Device::Cpu).unwrap();
    let (_, y) = run(&model, &[("x", Input::array(&[[1.0f32; 4]]))], "y");
    assert_eq!(y, [values.iter().sum::<f32>()]);
    let e = Weight::from_bytes::<f32, _>(&[4, 1], bytes, 2).unwrap_err();
    assert!(e.message.contains("16 bytes at offset 2"), "{e}");
}

#[test]
fn a_quantized_weight_is_close() {
    let ctx = ctx();
    let (k, n) = (64, 8);
    let w: Vec<f32> = (0..k * n).map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0).collect();
    let xs: Vec<f32> = (0..k).map(|i| ((i * 13 % 7) as f32 - 3.0) / 3.0).collect();
    let mut outs = Vec::new();
    for stored in [DType::F32, DType::Q8_0] {
        let b = Builder::new(&ctx).unwrap();
        let x = b.input("x", DType::F32, &[1, k]);
        let wv = b.param("w", Weight::new(&[k, n], w.clone()).unwrap().stored_as(stored));
        b.output("y", x.matmul(wv));
        let model = b.compile(Device::Cpu).unwrap();
        outs.push(run(&model, &[("x", Input::new(&[1, k], &xs).unwrap())], "y").1);
    }
    close(&outs[1], &outs[0], 0.03);
}

#[test]
fn loops_and_branches_run() {
    let ctx = ctx();
    let b = Builder::new(&ctx).unwrap();
    let start = b.input("start", DType::I32, &[1]);
    let inc = b.input("inc", DType::I32, &[1]);
    let limit = b.input("limit", DType::I32, &[1]);
    let pick = b.input("pick", DType::I32, &[1]);
    let [summed] = b.repeat([start], 4, |[c]| [c + inc]);
    let [doubled, _] = b.while_loop([start, start.less(limit)], 1, 100, |[x, _]| {
        let x = x + x;
        [x, x.less(limit)]
    });
    let chosen = b.if_else(pick, || summed, || doubled);
    b.output("summed", summed);
    b.output("doubled", doubled);
    b.output("chosen", chosen);
    let model = b.compile(Device::Cpu).unwrap();

    let mut s = model.session().unwrap();
    let (yes, no) = ([1i32], [0i32]);
    let inputs = |pick| {
        [
            ("start", Input::array(&[1i32])),
            ("inc", Input::array(&[2i32])),
            ("limit", Input::array(&[10i32])),
            ("pick", Input::array(pick)),
        ]
    };
    s.run(&inputs(&yes)).unwrap();
    let read = |s: &aion_engine::Session, name: &str| s.output(name).unwrap().to_vec::<i32>().unwrap()[0];
    assert_eq!(read(&s, "summed"), 9); // 1 + 2 * 4
    assert_eq!(read(&s, "doubled"), 16); // 1 → 2 → 4 → 8 → 16, where 16 < 10 stops it
    assert_eq!(read(&s, "chosen"), 9);
    s.run(&inputs(&no)).unwrap();
    assert_eq!(read(&s, "chosen"), 16);
}

#[test]
fn a_region_that_panics_fails_the_builder() {
    let ctx = ctx();
    let b = Builder::new(&ctx).unwrap();
    let x = b.input("x", DType::F32, &[1]);
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        b.repeat([x], 2, |_| panic!("in the body"));
    }));
    assert!(caught.is_err());
    assert!(b.check().unwrap_err().message.contains("panicked"));
}

#[test]
fn a_dynamic_axis_stays_dynamic_through_views_and_serves_any_size() {
    let ctx = ctx();
    let b = Builder::new(&ctx).unwrap();
    let x = b.input("x", DType::F32, &[1, 4, 8]).dynamic(1, "seq");
    let d = x.dims().unwrap();
    assert_eq!(format!("{d:?}"), "[1, seq, 8]");
    let heads = x.reshape([d[0], d[1], 2.into(), 4.into()]);
    assert_eq!(heads.shape().unwrap(), [1, 4, 2, 4]);
    assert_eq!(heads.dims().unwrap()[1], d[1]);
    // Merging two axes, and the last step.
    b.output("merged", heads.reshape([d[1] * 2, 4.into()]));
    b.output("last", x.slice([0.into(), d[1] - 1, 0.into()], [1, 1, 8]));
    b.output("heads", heads * 2.0);
    let path = common::scratch("graph_dynamic").join("m.aion");
    b.export(&path).unwrap();

    let model = ctx.load(&path, LoadOptions::default()).unwrap();
    for seq in [3, 5] {
        let xs: Vec<f32> = (0..seq * 8).map(|i| i as f32).collect();
        let (shape, y) = run(&model, &[("x", Input::new(&[1, seq, 8], &xs).unwrap())], "heads");
        assert_eq!(shape, [1, seq, 2, 4]);
        assert_eq!(y, xs.iter().map(|v| v * 2.0).collect::<Vec<_>>());
        let (shape, y) = run(&model, &[("x", Input::new(&[1, seq, 8], &xs).unwrap())], "merged");
        assert_eq!((shape, y), (vec![seq * 2, 4], xs.clone()));
        let (shape, y) = run(&model, &[("x", Input::new(&[1, seq, 8], &xs).unwrap())], "last");
        assert_eq!((shape, &y[..]), (vec![1, 1, 8], &xs[(seq - 1) * 8..]));
    }
}

#[test]
fn a_length_without_a_value_fails_the_builder() {
    let ctx = ctx();
    let b = Builder::new(&ctx).unwrap();
    let x = b.input("x", DType::F32, &[1, 4]).dynamic(1, "seq");
    let seq = x.dims().unwrap()[1];
    assert_eq!((3 + seq * 2 - 1).to_string(), "seq * 2 + 2");
    let _ = seq - 5;
    assert!(b.check().is_err());

    let (one, other) = (Builder::new(&ctx).unwrap(), Builder::new(&ctx).unwrap());
    let seq = one.input("x", DType::F32, &[4]).dynamic(0, "seq").dims().unwrap()[0];
    other.input("x", DType::F32, &[4]).reshape([seq, 1.into()]);
    assert!(other.check().unwrap_err().message.contains("another Builder"));
}

#[test]
fn views_and_selection() {
    let ctx = ctx();
    let b = Builder::new(&ctx).unwrap();
    let x = b.input("x", DType::F32, &[1, 6]);
    let mid = x.slice_last(2, 3);
    let (values, indices) = x.topk(2, -1);
    b.output("mid", mid);
    b.output("values", values);
    b.output("indices", indices.cast(DType::F32));
    b.output("argmax", x.argmax(-1).cast(DType::F32));
    b.output("sum", x.sum_all());
    let model = b.compile(Device::Cpu).unwrap();
    let mut s = model.session().unwrap();
    s.run(&[("x", Input::array(&[[3.0f32, 9.0, 1.0, 7.0, 9.0, 2.0]]))]).unwrap();
    let out = |n: &str| s.output(n).unwrap().to_vec::<f32>().unwrap();
    assert_eq!(out("mid"), [1.0, 7.0, 9.0]);
    assert_eq!(out("values"), [9.0, 9.0]);
    assert_eq!(out("indices"), [1.0, 4.0]); // ties to the lowest index
    assert_eq!(out("argmax"), [1.0]);
    assert_eq!(out("sum"), [31.0]);
}

#[test]
fn a_sequence_cache_is_allocated_and_carried_by_the_runtime() {
    let ctx = ctx();
    let b = Builder::new(&ctx).unwrap();
    let tokens = b.input("tokens", DType::I32, &[1, 1]);
    let at = b.input("at", DType::I32, &[1]);
    let cache = b.input("cache", DType::F32, &[1, 2, 1, 1]).dynamic(1, "C");
    let updated = cache.sequence_append(tokens.cast(DType::F32).reshape([1, 1, 1, 1]), at);
    b.state_output("cache_out", updated, cache);
    b.role(tokens, Role::Tokens { axis: 1 });
    b.role(at, Role::CacheWriteIndex);
    b.role(cache, Role::SequenceCache { axis: 1, capacity: Some("C"), growable: false, retained_history_tokens: 0 });
    let path = common::scratch("graph_cache").join("m.aion");
    b.export(&path).unwrap();

    let opts = LoadOptions { sequence_caches: CacheCapacity::Fixed(3), ..LoadOptions::default() };
    let model = ctx.load(&path, opts).unwrap();
    let mut s = model.session().unwrap();
    for token in [7i32, 9] {
        s.run(&[("tokens", Input::array(&[[token]]))]).unwrap();
    }
    assert_eq!(s.position(), 2);
    let cache = s.output("cache_out").unwrap();
    assert_eq!(cache.shape(), [1, 3, 1, 1]);
    assert_eq!(cache.to_vec::<f32>().unwrap(), [7.0, 9.0, 0.0]);
}

#[test]
fn a_misdeclared_role_names_its_input() {
    let ctx = ctx();
    let b = Builder::new(&ctx).unwrap();
    let new = b.input("new", DType::F32, &[1, 1]);
    let state = b.input("state", DType::F32, &[1, 1]);
    b.state_output("state_out", state + new, state);
    b.role(new, Role::Tokens { axis: 1 });
    let e = b.export(common::scratch("graph_bad_role").join("m.aion")).unwrap_err();
    assert_eq!(
        e.message,
        "builder_export_path_absolute: validation: input \"new\" has the role tokens, which takes i32, not f32"
    );
    assert_eq!(e.diagnostic.map(|d| d.code), Some("RoleDType"));
}

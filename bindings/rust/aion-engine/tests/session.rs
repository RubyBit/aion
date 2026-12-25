// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

mod common;

use aion_engine::{Axis, Context, DType, Input, LoadOptions, Model, Status};

const W: usize = 4;

fn model(name: &str, ctx: &Context) -> Model {
    let path = common::accumulator(&common::scratch(name), W);
    ctx.load(path, LoadOptions::default()).unwrap()
}

fn row(scale: f32) -> Vec<f32> {
    (1..=W).map(|i| i as f32 * scale).collect()
}

#[test]
fn model_describes_its_inputs_and_outputs() {
    let ctx = Context::cpu(1).unwrap();
    let m = model("describes", &ctx);
    let inputs: Vec<_> = m.inputs().iter().map(|i| (i.name.as_str(), i.dtype, i.shape.clone(), i.state)).collect();
    let shape = vec![Axis::Fixed(1), Axis::Fixed(W)];
    assert_eq!(inputs, [("x", DType::F32, shape.clone(), false), ("state_in", DType::F32, shape, false)]);
    let outputs: Vec<_> = m.outputs().iter().map(|o| (o.name.as_str(), o.state)).collect();
    assert_eq!(outputs, [("y", false), ("state_out", true)]);
}

#[test]
fn loads_from_memory_and_drops_the_bytes_once() {
    #[repr(align(64))]
    struct Aligned([u8; 1 << 16]);
    struct Package {
        room: Box<Aligned>,
        range: std::ops::Range<usize>,
        dropped: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }
    impl AsRef<[u8]> for Package {
        fn as_ref(&self) -> &[u8] {
            &self.room.0[self.range.clone()]
        }
    }
    impl Drop for Package {
        fn drop(&mut self) {
            self.dropped.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    let ctx = Context::cpu(1).unwrap();
    let file = std::fs::read(common::accumulator(&common::scratch("bytes"), W)).unwrap();
    for start in [0, 1] {
        let dropped = std::sync::Arc::default();
        let mut room = Box::new(Aligned([0; 1 << 16]));
        let range = start..start + file.len();
        room.0[range.clone()].copy_from_slice(&file);
        let package = Package { room, range, dropped: std::sync::Arc::clone(&dropped) };
        let m = ctx.load_bytes(package, LoadOptions::default()).unwrap();
        let count = || dropped.load(std::sync::atomic::Ordering::SeqCst);
        assert_eq!(count(), start, "aligned bytes are used in place, others copied");
        let mut s = m.session().unwrap();
        drop(m);
        s.run(&[("x", x(&row(1.0)))]).unwrap();
        assert_eq!(s.output("y").unwrap().to_vec::<f32>().unwrap(), row(2.0));
        drop(s);
        assert_eq!(count(), 1);
    }
    assert!(ctx.load_bytes(b"not a model".as_slice(), LoadOptions::default()).is_err());
}

fn x(data: &[f32]) -> Input<'_> {
    Input::new(&[1, W], data).unwrap()
}

#[test]
fn runs_carry_state_and_outputs_are_snapshots() {
    let ctx = Context::cpu(2).unwrap();
    let m = model("runs", &ctx);
    let mut s = m.session().unwrap();
    let one = row(1.0);

    s.run(&[("x", x(&one))]).unwrap();
    let first = s.output("state_out").unwrap();
    assert_eq!(&*s.output("y").unwrap().view::<f32>().unwrap(), row(2.0));
    assert_eq!(&*first.view::<f32>().unwrap(), row(2.0));

    s.run(&[("x", x(&one))]).unwrap();
    assert_eq!(s.output("state_out").unwrap().to_vec::<f32>().unwrap(), row(4.0));
    assert_eq!(&*first.view::<f32>().unwrap(), row(2.0), "a later run changed an earlier output");

    s.reset_state().unwrap();
    s.run(&[("x", x(&one))]).unwrap();
    assert_eq!(s.output("state_out").unwrap().to_vec::<f32>().unwrap(), row(2.0));
}

#[test]
fn inputs_are_the_callers_memory_read_in_place_or_converted() {
    let ctx = Context::cpu(1).unwrap();
    let m = model("inputs", &ctx);
    let mut s = m.session().unwrap();

    // A buffer rewritten between runs, as a stream does.
    let mut buf = row(1.0);
    s.run(&[("x", x(&buf))]).unwrap();
    buf.copy_from_slice(&row(10.0));
    s.run(&[("x", x(&buf))]).unwrap();
    assert_eq!(s.output("y").unwrap().to_vec::<f32>().unwrap(), row(20.0));
    assert_eq!(s.output("state_out").unwrap().to_vec::<f32>().unwrap(), row(22.0));
    assert_eq!(buf, row(10.0), "a run wrote its input");

    // Shapes from fixed arrays; f64 and i64 convert on the way in.
    let arr = [[1.0f64, 2.0, 3.0, 4.0]];
    assert_eq!(Input::array(&arr).shape(), [1, W]);
    assert_eq!(Input::array(&7i32).shape(), Vec::<usize>::new());
    s.reset_state().unwrap();
    s.run(&[("x", Input::array(&arr))]).unwrap();
    assert_eq!(s.output("y").unwrap().to_vec::<f32>().unwrap(), row(2.0));

    // An output feeds the next run, read in place.
    let y = s.output("y").unwrap().view::<f32>().unwrap();
    s.run(&[("x", Input::from(&y))]).unwrap();
    assert_eq!(s.output("y").unwrap().to_vec::<f32>().unwrap(), row(4.0));

    // An input not given is zeros.
    s.reset_state().unwrap();
    s.run(&[]).unwrap();
    assert_eq!(s.output("state_out").unwrap().to_vec::<f32>().unwrap(), row(0.0));
}

#[test]
fn set_state_seeds_the_next_run_and_carries_between_sessions() {
    let ctx = Context::cpu(1).unwrap();
    let m = model("set_state", &ctx);
    let (mut a, mut b) = (m.session().unwrap(), m.session().unwrap());
    let one = row(1.0);

    let mut seed = row(100.0);
    a.set_state("state_in", x(&seed)).unwrap();
    seed.fill(0.0); // copied in: the buffer is free again
    a.run(&[("x", x(&one))]).unwrap();
    assert_eq!(a.output("state_out").unwrap().to_vec::<f32>().unwrap(), row(102.0));

    // a's state as b's start, through a view of the state output.
    let state = a.output("state_out").unwrap().view::<f32>().unwrap();
    b.set_state("state_in", Input::from(&state)).unwrap();
    b.run(&[("x", x(&one))]).unwrap();
    assert_eq!(b.output("state_out").unwrap().to_vec::<f32>().unwrap(), row(104.0));

    // A reset drops a value set and not yet run from.
    a.set_state("state_in", x(&seed)).unwrap();
    a.reset_state().unwrap();
    a.run(&[("x", x(&one))]).unwrap();
    assert_eq!(a.output("state_out").unwrap().to_vec::<f32>().unwrap(), row(2.0));
}

#[test]
fn sessions_of_one_model_keep_separate_state() {
    let ctx = Context::cpu(1).unwrap();
    let m = model("separate", &ctx);
    let mut a = m.session().unwrap();
    let mut b = m.session().unwrap();
    let (xa, xb) = (row(1.0), row(100.0));
    for _ in 0..3 {
        a.run(&[("x", x(&xa))]).unwrap();
    }
    b.run(&[("x", x(&xb))]).unwrap();
    assert_eq!(a.output("state_out").unwrap().to_vec::<f32>().unwrap(), row(6.0));
    assert_eq!(b.output("state_out").unwrap().to_vec::<f32>().unwrap(), row(200.0));
}

#[test]
fn sessions_run_on_several_threads_at_once_from_one_input() {
    const THREADS: usize = 4;
    const RUNS: usize = 25;
    let ctx = Context::builder().threads(4).lanes(2).build().unwrap();
    let m = model("threads", &ctx);
    let shared = row(1.0);
    let input = x(&shared); // one input, read by every thread's runs at once
    std::thread::scope(|scope| {
        for t in 0..THREADS {
            let (m, input) = (&m, &input);
            scope.spawn(move || {
                let mut s = m.session().unwrap();
                for _ in 0..=t {
                    s.run(&[("x", *input)]).unwrap();
                }
                for _ in 0..RUNS {
                    s.run(&[("x", *input)]).unwrap();
                }
                let got = s.output("state_out").unwrap().to_vec::<f32>().unwrap();
                assert_eq!(got, row(2.0 * (RUNS + t + 1) as f32), "thread {t}");
            });
        }
    });
}

#[test]
fn sessions_and_models_outlive_what_made_them() {
    let mut s = {
        let ctx = Context::cpu(1).unwrap();
        let m = model("outlive", &ctx);
        m.session().unwrap()
    };
    s.run(&[("x", x(&row(1.0)))]).unwrap();
    let out = s.output("y").unwrap();
    let view = out.view::<f32>().unwrap();
    drop(out);
    drop(s);
    assert_eq!(&*view, row(2.0));
}

#[test]
fn errors_say_what_failed() {
    let ctx = Context::cpu(1).unwrap();
    let m = model("errors", &ctx);
    let mut s = m.session().unwrap();
    let one = row(1.0);

    let e = s.run(&[("nope", x(&one))]).unwrap_err();
    assert_eq!(e.status, Status::InvalidArgument);
    assert!(e.message.starts_with("session_run: "), "{e}");
    assert_eq!(e.diagnostic.map(|d| d.code), Some("UnknownInput"));

    let wide = vec![0.0f32; W + 1];
    let e = s.run(&[("x", Input::new(&[1, W + 1], &wide).unwrap())]).unwrap_err();
    assert_eq!(e.status, Status::InvalidArgument, "{e}");
    assert!(e.message.starts_with("session_run: ") && e.message.contains("\"x\""), "{e}");
    assert_eq!(e.diagnostic.map(|d| d.code), Some("InputShapeMismatch"), "{e}");

    let e = s.run(&[("state_in", x(&one))]).unwrap_err();
    assert_eq!(e.diagnostic.map(|d| d.code), Some("StateInput"), "{e}");
    let e = s.set_state("x", x(&one)).unwrap_err();
    assert!(e.message.starts_with("session_set_state: "), "{e}");
    assert_eq!(e.diagnostic.map(|d| d.code), Some("NotState"), "{e}");
    let ints = [[1i32, 2, 3, 4]];
    assert_eq!(
        s.run(&[("x", Input::array(&ints))]).unwrap_err().diagnostic.map(|d| d.code),
        Some("InputDTypeMismatch")
    );

    s.run(&[("x", x(&one))]).unwrap();
    assert_eq!(s.output("y").unwrap().view::<i32>().unwrap_err().status, Status::InvalidArgument);
    assert_eq!(Input::new(&[3], &[1.0f32]).unwrap_err().status, Status::InvalidArgument);

    assert!(ctx.load(common::scratch("errors-missing").join("missing.aion"), LoadOptions::default()).is_err());
    assert_eq!(Context::builder().threads(0).build().unwrap_err().status, Status::InvalidArgument);
}

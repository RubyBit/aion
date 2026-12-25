# aion-engine

Run [aion](https://github.com/RubyBit/aion) models (`.aion` packages) from Rust,
on CPUs and, with the `gpu` feature, GPUs.

```rust
use aion_engine::{Context, Input, LoadOptions};

let ctx = Context::cpu(8)?;
let model = ctx.load("model.aion", LoadOptions::default())?; // weights, shared
let mut session = model.session()?;                         // one request

let x = [[1.0f32, 2.0, 3.0, 4.0]];
session.run(&[("x", Input::array(&x))])?;
let y = session.output("y")?;
println!("{:?}", &*y.view::<f32>()?);
```

- **Loading.** `Context::load` maps a file; `Context::load_bytes` takes its contents, from
  `include_bytes!` or a `Vec<u8>`. `Model::inputs` and `Model::outputs` give each one's
  shape, a free axis by name.
- **Threads.** `Context` and `Model` are shared freely between threads. A
  `Session` is one request: sessions of one model run in parallel and share its
  weights and compiled programs. `ContextBuilder::lanes` sets how many runs the
  CPU executes at once (default 1: each run gets every thread).
- **Inputs.** A run borrows them for the call and holds nothing after:
  `Input::new(&shape, &slice)`, `Input::array(&[[..]])` (shape from the type),
  an output's view, or an `ndarray` array. They are read in place when already
  what the model takes, converted otherwise, and never written. An input a run
  is not given is zeros.
- **State.** KV caches and a stream's carries belong to the session: they start
  at zeros, or where `Session::set_state` puts them, and each run carries them
  on. `reset_state` starts the next sequence.
- **Outputs.** Each is a tensor of its own that later runs leave alone. Read it
  with `Tensor::view` (no copy) or `Tensor::to_vec` (converted).
- **Async.** Calls block; run them on a blocking thread.

## Building models

`graph::Builder` builds a model in Rust: compile it to run now, or export it
as a `.aion` file any language loads.

```rust
use aion_engine::{DType, Device, graph::{Builder, Weight}};

let b = Builder::new(&ctx)?;
let x = b.input("x", DType::F32, &[1, 4]);
let w = b.param("w", Weight::new(&[4, 4], vec![1.0f32; 16])?);
b.output("y", (x.matmul(w) + 1.0).relu());
let model = b.compile(Device::Cpu)?; // or b.export("model.aion")?
```

Values are handles you copy freely, with operators for arithmetic. An
operation does not return a `Result`: the first error is kept, with what was
wrong, and `compile` or `export` returns it. Scopes, loops and branches take
closures. A weight is memory you hand over (a `Vec`, or bytes of a
memory-mapped file at any offset); it is read in place where the model can,
and dropped once nothing needs it.

`nn` has the same layers as aion's Python and Zig `nn` (`Linear`,
`Embedding`, the norms, convolutions, `LstmCell`, `FeedForward`, `GatedMlp`,
`Attention` with `KvCache`, `Sequential`, `Residual`, ...), and binds the same
weights under the same names, so a model built in any of the three exports the
same file (`tests/nn_parity` checks this in CI):

```rust
use aion_engine::nn::{Activation, FeedForward, Layer, Linear};

let ffn = FeedForward::new(Linear::new(w1), Linear::new(w2)).act(Activation::Gelu).named("ffn");
b.output("y", ffn.forward(x)); // binds ffn/fc1/weight and ffn/fc2/weight
```

A layer is its weights and settings, not tied to a builder. Its weights bind
under its name, or under the field or position its parent holds it at; one
without a name binds in its caller's scope, and two different weights under one
name is an error, never renumbered. A `Weight` is the weight itself: give one
`Weight` to two layers (an embedding and a tied output head) and the model has
one table.

## Features

- `gpu`: the GPU backend, WebGPU through wgpu-native, which is linked as a
  shared library that ships next to your program. See the
  [`aion-engine-sys` README](../aion-engine-sys/README.md) for building and
  shipping it.
- `half`: `half::f16` and `half::bf16` as elements.
- `ndarray`: `ndarray` arrays and views, of any layout, as inputs.

Building needs Zig, as `aion-engine-sys` compiles aion from source.

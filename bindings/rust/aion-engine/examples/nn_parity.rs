// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

//! The nn parity models (`tests/nn_parity`), built with `aion_engine::nn` and
//! exported to a folder; `check.py` requires the Python and Zig builds to give
//! the same files.
//!
//! ```text
//! cargo run --example nn_parity -- OUT_DIR
//! ```

use aion_engine::graph::{Builder, Conv2d as Conv2dOpts, PoolKind, Weight};
use aion_engine::nn::{
    self, Activation, Attention, Conv1d, Conv2d, Embedding, FeedForward, GatedMlp, Glu, KvCache, KvCacheOptions, Layer,
    LayerNorm, Linear, LstmCell, Pool2d, RelPosSelfAttention, Residual, RmsNorm, Rope, Sequential,
};
use aion_engine::{Context, DType, Result};
use std::path::Path;

/// `((i * 7 + seed * 13) % 23 - 11) / 16` for flat index `i`: exact in f32.
fn w(seed: i64, shape: &[usize]) -> Weight {
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n as i64).map(|i| (((i * 7 + seed * 13) % 23) - 11) as f32 / 16.0).collect();
    Weight::new(shape, data).expect("a parity weight")
}

fn mlp(b: &Builder) -> Result<()> {
    let x = b.input("x", DType::F32, &[2, 8]);
    let ffn = FeedForward::new(Linear::new(w(1, &[16, 8])).with_bias(w(2, &[16])), Linear::new(w(3, &[8, 16])))
        .act(Activation::Gelu)
        .named("ffn");
    let norm = RmsNorm::new(w(4, &[8])).named("norm");
    let res = Residual::new(Linear::new(w(5, &[8, 8]))).scale(0.5).named("res");
    let head = Sequential::new()
        .push(Linear::new(w(6, &[8, 8])))
        .push(Activation::Relu)
        .push(Linear::new(w(7, &[4, 8])))
        .named("head");
    let h = res.forward(norm.forward(ffn.forward(x)));
    b.output("y", h);
    b.output("logits", head.forward(h));
    Ok(())
}

fn attn(b: &Builder) -> Result<()> {
    let x = b.input("x", DType::F32, &[1, 4, 16]).dynamic(1, "seq");
    let positions = b.input("positions", DType::I32, &[1, 4]).dynamic(1, "seq");
    let write_index = b.input("write_index", DType::I32, &[1]);
    let visible_end = b.input("visible_end", DType::I32, &[1]);
    let layer = Attention::new(Linear::new(w(11, &[16, 16])), Linear::new(w(12, &[16, 16])), 4, 2, 4, 0.5)
        .with_kv(Linear::new(w(13, &[8, 16])), Linear::new(w(14, &[8, 16])))
        .named("attn");
    let (q, k, v) = layer.project(x);
    let (k, v) = (k.expect("k"), v.expect("v"));
    let rope = Rope::new(10000.0);
    let (q, k) = (q.rope(positions, rope), k.rope(positions, rope));
    let mut k_cache = KvCache::new(b, "k_cache", 1, 2, 4, KvCacheOptions::fixed(8));
    let mut v_cache = KvCache::new(b, "v_cache", 1, 2, 4, KvCacheOptions::fixed(8));
    let keys = k_cache.append(k, write_index);
    let values = v_cache.append(v, write_index);
    b.output("y", layer.attend(q, keys, values, Some(positions), Some(visible_end)));
    k_cache.declare("k_cache_out");
    v_cache.declare("v_cache_out");
    Ok(())
}

fn conv(b: &Builder) -> Result<()> {
    let x = b.input("x", DType::F32, &[1, 12, 4]);
    let h = Conv1d::new(w(21, &[3, 4, 8])).with_bias(w(22, &[8])).causal().named("conv").forward(x).silu();
    let mut dw = Conv1d::new(w(23, &[3, 1, 8])).depthwise()?.named("dw");
    dw.opts.pad_left = 1;
    dw.opts.pad_right = 1;
    let h = dw.forward(h);
    let h = LayerNorm::new(w(24, &[8])).with_bias(w(25, &[8])).named("ln").forward(h);
    b.output("y", Glu::new(Linear::new(w(26, &[8, 8]))).named("glu").forward(h));
    let image = b.input("image", DType::F32, &[1, 6, 6, 2]);
    let c = Conv2d::new(w(27, &[3, 3, 2, 4]))
        .with_bias(w(28, &[4]))
        .opts(Conv2dOpts { pad_h: (1, 1), pad_w: (1, 1), ..Conv2dOpts::default() })
        .named("conv2d");
    b.output("pooled", Pool2d::new(PoolKind::Max, 2, 2).forward(c.forward(image).relu()));
    Ok(())
}

fn lstm(b: &Builder) -> Result<()> {
    let x = b.input("x", DType::F32, &[1, 4]);
    let h = b.input("h", DType::F32, &[1, 8]);
    let c = b.input("c", DType::F32, &[1, 8]);
    let q8 = |seed, shape: &[usize]| w(seed, shape).stored_as(DType::Q8_0);
    let cell = LstmCell::new(q8(31, &[4, 32]), q8(32, &[8, 32])).with_bias(w(33, &[32]), w(34, &[32])).named("lstm");
    let (h_out, c_out) = cell.forward(x, h, c);
    b.output("h_out", h_out);
    b.output("c_out", c_out);
    Ok(())
}

fn quant(b: &Builder) -> Result<()> {
    let ids = b.input("ids", DType::I32, &[1, 3]);
    let table = w(41, &[16, 32]).stored_as(DType::Q8_0);
    let h = nn::scale(Embedding::new(table.clone()).named("embed").forward(ids), 2.0);
    let q8 = |seed, shape: &[usize]| Linear::new(w(seed, shape).stored_as(DType::Q8_0));
    let mlp = GatedMlp::new(q8(42, &[64, 32]), q8(43, &[64, 32]), q8(44, &[32, 64])).named("mlp");
    let h = h + mlp.forward(h);
    let h = RmsNorm::identity(&[32]).named("final_norm").forward(h);
    // Tied: the embedding's `Weight`, so one table.
    let logits = Linear::new(table).named("lm_head").forward(h);
    b.output("logits", nn::softcap(logits, 30.0));
    Ok(())
}

fn relpos(b: &Builder) -> Result<()> {
    let x = b.input("x", DType::F32, &[1, 5, 8]);
    let mask = b.input("mask", DType::F32, &[5, 5]);
    let p = |seed| Linear::new(w(seed, &[8, 8]));
    let layer = RelPosSelfAttention::new(p(51), p(52), p(53), p(54), w(55, &[2, 4, 9]), 0.5)
        .pos_bias_u(w(56, &[2, 4]))
        .pos_bias_v(w(57, &[2, 4]))
        .named("self_attn");
    b.output("y", layer.forward(x, Some(mask)));
    Ok(())
}

fn main() -> Result<()> {
    let Some(out) = std::env::args().nth(1) else {
        eprintln!("usage: nn_parity OUT_DIR");
        std::process::exit(2);
    };
    let out = Path::new(&out);
    std::fs::create_dir_all(out).expect("create the output folder");
    let ctx = Context::cpu(1)?;
    type Build = fn(&Builder) -> Result<()>;
    let models: [(&str, Build); 6] =
        [("mlp", mlp), ("attn", attn), ("conv", conv), ("lstm", lstm), ("quant", quant), ("relpos", relpos)];
    for (name, build) in models {
        let b = Builder::new(&ctx)?;
        build(&b)?;
        b.export(out.join(format!("{name}.aion")))?;
    }
    Ok(())
}

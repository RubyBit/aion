# SPDX-License-Identifier: Apache-2.0
"""The nn parity models, built with Python's `aion.nn` and exported to a folder.

`models.zig` and the Rust `nn_parity` example build the same models with the
same weights; `check.py` requires all three folders to hold identical files.
Change one, change all three.

    python tests/nn_parity/models.py OUT_DIR
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import aion
from aion import nn


def w(seed: int, *shape: int) -> np.ndarray:
    """Deterministic weights, exact in f32 in every language:
    `((i * 7 + seed * 13) % 23 - 11) / 16` for flat index `i`."""
    i = np.arange(int(np.prod(shape)), dtype=np.int64)
    return (((i * 7 + seed * 13) % 23 - 11) / 16).astype(np.float32).reshape(shape)


def mlp(b: aion.Builder) -> None:
    x = b.input((2, 8)).rename("x")
    ffn = nn.FeedForward(w(1, 16, 8), w(3, 8, 16), bias1=w(2, 16), act="gelu", name="ffn")
    norm = nn.RMSNorm(w(4, 8), name="norm")
    res = nn.Residual(nn.Linear(w(5, 8, 8)), scale=0.5, name="res")
    head = nn.Sequential(nn.Linear(w(6, 8, 8)), nn.Activation("relu"), nn.Linear(w(7, 4, 8)), name="head")
    h = res(norm(ffn(x)))
    b.mark_output(h, "y")
    b.mark_output(head(h), "logits")


def attn(b: aion.Builder) -> None:
    x = b.input((1, 4, 16), dynamic={1: "seq"}).rename("x")
    positions = b.input((1, 4), dtype=aion.int32, dynamic={1: "seq"}).rename("positions")
    write_index = b.input((1,), dtype=aion.int32).rename("write_index")
    visible_end = b.input((1,), dtype=aion.int32).rename("visible_end")
    layer = nn.Attention(w(11, 16, 16), w(12, 16, 16), k_proj=w(13, 8, 16), v_proj=w(14, 8, 16),
                         heads=4, kv_heads=2, head_dim=4, scale=0.5, name="attn")
    q, k, v = layer.project(x)
    assert k is not None and v is not None
    rope = nn.RoPE()
    q, k = rope(q, positions), rope(k, positions)
    k_cache = nn.KVCache(b, 1, 2, 4, name="k_cache", capacity=8)
    v_cache = nn.KVCache(b, 1, 2, 4, name="v_cache", capacity=8)
    keys = k_cache.append(k, write_index)
    values = v_cache.append(v, write_index)
    b.mark_output(layer.attend(q, keys, values, positions, visible_end), "y")
    b.mark_output(k_cache.current, "k_cache_out")
    b.mark_output(v_cache.current, "v_cache_out")
    k_cache.declare()
    v_cache.declare()


def conv(b: aion.Builder) -> None:
    x = b.input((1, 12, 4)).rename("x")
    h = nn.Conv1D(w(21, 3, 4, 8), w(22, 8), name="conv", **nn.Conv1D.causal_pad(3))(x).silu()
    h = nn.DepthwiseConv1D(w(23, 3, 1, 8), pad_left=1, pad_right=1, name="dw")(h)
    h = nn.LayerNorm(w(24, 8), w(25, 8), name="ln")(h)
    b.mark_output(nn.GLU(w(26, 8, 8), name="glu")(h), "y")
    image = b.input((1, 6, 6, 2)).rename("image")
    c = nn.Conv2D(w(27, 3, 3, 2, 4), w(28, 4), pad_top=1, pad_bottom=1, pad_left=1, pad_right=1, name="conv2d")
    b.mark_output(nn.MaxPool2D(2)(c(image).relu()), "pooled")


def lstm(b: aion.Builder) -> None:
    x = b.input((1, 4)).rename("x")
    h = b.input((1, 8)).rename("h")
    c = b.input((1, 8)).rename("c")
    cell = nn.LSTMCell(w(31, 4, 32), w(32, 8, 32), w(33, 32), w(34, 32), dtype=aion.q8_0, name="lstm")
    h_out, c_out = cell(x, h, c)
    b.mark_output(h_out, "h_out")
    b.mark_output(c_out, "c_out")


def quant(b: aion.Builder) -> None:
    ids = b.input((1, 3), dtype=aion.int32).rename("ids")
    embed = nn.Embedding(w(41, 16, 32), dtype=aion.q8_0, name="embed")
    h = nn.functional.scale(embed(ids), 2.0)
    mlp = nn.GatedMLP(w(42, 64, 32), w(43, 64, 32), w(44, 32, 64), dtype=aion.q8_0, name="mlp")
    h = h + mlp(h)
    h = nn.RMSNorm(normalized_shape=(32,), name="final_norm")(h)
    # Tied: the embedding's Parameter, so one table.
    logits = nn.Linear(embed.weight, name="lm_head")(h)
    b.mark_output(nn.functional.softcap(logits, 30.0), "logits")


def relpos(b: aion.Builder) -> None:
    x = b.input((1, 5, 8)).rename("x")
    mask = b.input((5, 5)).rename("mask")
    layer = nn.RelPosSelfAttention(w(51, 8, 8), w(52, 8, 8), w(53, 8, 8), w(54, 8, 8),
                                   w(55, 2, 4, 9), w(56, 2, 4), w(57, 2, 4), scale=0.5, name="self_attn")
    b.mark_output(layer(x, mask=mask), "y")


MODELS = {"mlp": mlp, "attn": attn, "conv": conv, "lstm": lstm, "quant": quant, "relpos": relpos}


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ctx = aion.Context(thread_count=1)
    for name, build in MODELS.items():
        with aion.Builder(ctx=ctx) as b:
            build(b)
            b.export(str(out / f"{name}.aion"))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))

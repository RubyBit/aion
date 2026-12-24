# SPDX-License-Identifier: Apache-2.0
"""The `aion.nn` layer catalog.

Each layer is checked against a hand-computed NumPy reference rather than against
another Aion path, so a wrong lowering cannot agree with itself. Naming is
asserted too: a parameter's path is what a loaded model looks it up by.
"""
from __future__ import annotations

import numpy as np
import pytest

import aion
from aion import nn


@pytest.fixture
def ctx():
    c = aion.Context(thread_count=1)
    try:
        yield c
    finally:
        c.close()


@pytest.fixture
def b(ctx):
    builder = aion.Builder(ctx=ctx)
    try:
        yield builder
    finally:
        builder.close()


def run(b, out, feed):
    """Compile `out` and run it once against `feed`."""
    model = b.compile({"y": out})
    session = model.session()
    try:
        return session.run(feed)["y"]
    finally:
        model.close()


# --- norms -----------------------------------------------------------------
def test_rmsnorm_with_gamma_only_synthesizes_a_zero_beta(b):
    d = 4
    x_np = np.array([[1.0, -2.0, 3.0, -4.0]], np.float32)
    g_np = np.array([2.0, 0.5, 1.0, -1.0], np.float32)

    x = b.input((1, d)).rename("x")
    y = nn.RMSNorm(g_np)(x)
    got = run(b, y, {"x": x_np})

    rms = np.sqrt(np.mean(x_np**2) + 1e-6)
    assert np.allclose(got, x_np / rms * g_np, atol=1e-5)


def test_parameterless_rmsnorm_normalizes_without_scaling(b):
    x_np = np.array([[3.0, 4.0, 0.0, 0.0]], np.float32)
    x = b.input((1, 4)).rename("x")
    # Both identities come from the Builder's shared constants.
    y = nn.RMSNorm(normalized_shape=(4,))(x)
    got = run(b, y, {"x": x_np})

    rms = np.sqrt(np.mean(x_np**2) + 1e-6)
    assert np.allclose(got, x_np / rms, atol=1e-5)


def test_rmsnorm_without_gamma_or_shape_is_rejected():
    with pytest.raises(ValueError, match="normalized_shape"):
        nn.RMSNorm()


def test_layernorm_applies_gamma_and_beta(b):
    x_np = np.array([[1.0, 2.0, 3.0, 4.0]], np.float32)
    g = np.ones(4, np.float32)
    beta = np.full(4, 0.5, np.float32)

    x = b.input((1, 4)).rename("x")
    got = run(b, nn.LayerNorm(g, beta)(x), {"x": x_np})

    ref = (x_np - x_np.mean()) / np.sqrt(x_np.var() + 1e-5) + 0.5
    assert np.allclose(got, ref, atol=1e-4)


def test_same_width_norms_share_one_identity_constant(b):
    g = np.ones(8, np.float32)
    n1, n2 = nn.RMSNorm(g, name="n1"), nn.RMSNorm(g, name="n2")
    x = b.input((1, 8))
    n1(x)
    n2(x)
    # One zeros vector serves both, so a 35-layer model pays for one.
    assert b.zeros(8).id == b.zeros(8).id
    assert b.param_kind(b.zeros(8)) == "synthesized"


# --- linear / embedding ------------------------------------------------------
def test_linear_with_bias_and_alpha(b):
    x_np = np.array([[1.0, 2.0]], np.float32)
    w = np.eye(2, dtype=np.float32)
    bias = np.array([0.5, -0.5], np.float32)

    x = b.input((1, 2)).rename("x")
    got = run(b, nn.Linear(w, bias, alpha=3.0)(x), {"x": x_np})
    assert np.allclose(got, x_np * 3.0 + bias)


def test_linear_2d_weight_serves_a_3d_activation(b):
    """matmul aligns operand ranks, so no `[1, in, out]` reshape is needed."""
    x_np = np.arange(4, dtype=np.float32).reshape(1, 2, 2)
    w = np.eye(2, dtype=np.float32)

    x = b.input((1, 2, 2)).rename("x")
    got = run(b, nn.Linear(w)(x), {"x": x_np})
    assert np.allclose(got, x_np)


def test_embedding_lookup(b):
    table = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], np.float32)
    ids = b.input((1, 2), dtype=aion.int32).rename("ids")
    got = run(b, nn.Embedding(table)(ids), {"ids": np.array([[2, 0]], np.int32)})
    assert np.allclose(got, [[[5.0, 6.0], [1.0, 2.0]]])


# --- blocks ------------------------------------------------------------------
def test_gated_mlp_multiplies_the_two_projections(b):
    # in=1, ffn=2, weights `[out, in]`. This layer only ever describes the two
    # projections, the way checkpoints ship them.
    gate = np.array([[1.0], [2.0]], np.float32)
    up = np.array([[10.0], [20.0]], np.float32)
    down = np.array([[1.0, 1.0]], np.float32)  # sums the two ffn lanes

    x = b.input((1, 1)).rename("x")
    y = nn.GatedMLP(gate, up, down, act="silu")(x)
    got = run(b, y, {"x": np.array([[1.0]], np.float32)})

    silu = lambda v: v / (1.0 + np.exp(-v))
    assert np.allclose(got, silu(1.0) * 10.0 + silu(2.0) * 20.0, atol=1e-4)


def nmse(a, b):
    """Normalized mean squared error. Scale-free: an absolute bound would really
    be a bound on the operands' magnitudes."""
    return float(np.sum((a - b) ** 2) / np.sum(a**2))


def run_q8(w, x, *, rows):
    """`x @ w.T` over a q8 `[out, in]` weight (a `Linear`), or the same product
    over its `[in, out]` transpose as a plain matmul."""
    with aion.Context(thread_count=1) as c, aion.Builder(ctx=c) as bb:
        xi = bb.input(x.shape).rename("x")
        if rows:
            return run(bb, nn.Linear(w, dtype=aion.q8_0)(xi), {"x": x})
        wi = bb.param(np.ascontiguousarray(w.T), "w", dtype=aion.q8_0)
        return run(bb, bb.matmul(xi, wi), {"x": x})


def test_a_linear_weight_matches_its_transpose():
    # A `Linear` contracts against its `[out, in]` weight's rows, so it and a plain
    # matmul over the transpose are the same layer — and the same arithmetic,
    # whichever kernel each picks. Sized past one q8 block and one N panel so the
    # blocked kernels are what run.
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((320, 96)) * 0.1).astype(np.float32)
    x = (rng.standard_normal((2, 5, 96)) * 0.5).astype(np.float32)

    got = run_q8(w, x, rows=True)
    ref = run_q8(w, x, rows=False)
    exact = x @ w.T
    assert got.shape == ref.shape == exact.shape

    # They agree to float association, not merely to q8's error.
    assert nmse(got, ref) < 1e-12

    # And neither is quietly garbage. A q8 step is `blockmax / 127` and its error
    # is uniform across it, so an operand adds `(step**2 / 12) / mean(v**2)` to the
    # NMSE of a dot; for normal data a 32-wide block's max is ~2.2 sigma, giving
    # ~4.8 / (12 * 127**2) = 2.5e-5 for each of the weight and the activation.
    assert nmse(exact, got) < 2e-4


def test_gated_mlp_rejects_mismatched_gate_and_up_widths():
    with pytest.raises(ValueError, match="same output width"):
        nn.GatedMLP(
            np.ones((3, 1), np.float32),
            np.ones((2, 1), np.float32),
            np.ones((1, 1), np.float32),
        )


def test_glu_gates_one_half_with_the_other(b):
    w = np.array([[1.0], [2.0], [0.0], [100.0]], np.float32)  # [out, in]
    x = b.input((1, 1)).rename("x")
    got = run(b, nn.GLU(w)(x), {"x": np.array([[1.0]], np.float32)})
    # a = [1, 2], g = [0, 100] -> a * sigmoid(g)
    assert np.allclose(got, [[0.5, 2.0]], atol=1e-5)


def test_sequential_and_residual(b):
    eye = np.eye(2, dtype=np.float32)
    x_np = np.array([[1.0, -2.0]], np.float32)

    block = nn.Residual(
        nn.Sequential(nn.Linear(eye), nn.Activation("relu"), nn.Linear(eye)),
        scale=0.5,
    )
    x = b.input((1, 2)).rename("x")
    got = run(b, block(x), {"x": x_np})
    # x + 0.5 * relu(x)
    assert np.allclose(got, x_np + 0.5 * np.maximum(x_np, 0.0))


def test_lstm_cell_returns_h_and_c(b):
    h_size = 2
    w_ih = np.zeros((2, 4 * h_size), np.float32)
    w_hh = np.zeros((h_size, 4 * h_size), np.float32)
    cell = nn.LSTMCell(w_ih, w_hh)

    x = b.input((1, 2)).rename("x")
    h0 = b.input((1, h_size)).rename("h")
    c0 = b.input((1, h_size)).rename("c")
    h, c = cell(x, h0, c0)
    assert h.shape == (1, h_size) and c.shape == (1, h_size)


# q8_0's widths end inside a block of 32, and its weights round.
@pytest.mark.parametrize("dtype, inp, hid, atol", [(aion.float32, 3, 4, 1e-5), (aion.q8_0, 86, 48, 0.15)])
def test_lstm_cell_matches_pytorchs_gates(b, dtype, inp, hid, atol):
    rng = np.random.default_rng(3)
    batch = 2
    w_ih, w_hh = rng.standard_normal((inp, 4 * hid), np.float32), rng.standard_normal((hid, 4 * hid), np.float32)
    b_ih, b_hh = rng.standard_normal(4 * hid, np.float32), rng.standard_normal(4 * hid, np.float32)
    x, h, c = (rng.standard_normal((batch, n), np.float32) for n in (inp, hid, hid))

    cell = nn.LSTMCell(w_ih, w_hh, b_ih, b_hh, dtype=dtype, name="lstm")
    xi, hi, ci = (b.input(v.shape).rename(n) for v, n in ((x, "x"), (h, "h"), (c, "c")))
    h_t, c_t = cell(xi, hi, ci)
    model = b.compile({"h": h_t, "c": c_t})
    try:
        got = model.session().run({"x": x, "h": h, "c": c})
    finally:
        model.close()

    sig = lambda v: 1.0 / (1.0 + np.exp(-v))
    i, f, g, o = np.split(x @ w_ih + h @ w_hh + b_ih + b_hh, 4, axis=1)
    want_c = sig(f) * c + sig(i) * np.tanh(g)
    np.testing.assert_allclose(got["c"], want_c, atol=atol)
    np.testing.assert_allclose(got["h"], sig(o) * np.tanh(want_c), atol=atol)


def test_lstm_cell_rejects_a_lone_bias():
    with pytest.raises(ValueError, match="pair"):
        nn.LSTMCell(
            np.zeros((2, 8), np.float32),
            np.zeros((2, 8), np.float32),
            b_ih=np.zeros(8, np.float32),
        )


def test_depthwise_conv_derives_groups_and_rejects_dense(b):
    channels = 3
    w = np.array([2.0, 3.0, 4.0], np.float32).reshape(1, 1, channels)
    dw = nn.DepthwiseConv1D(w)
    assert dw.opts["groups"] == channels

    x = b.input((1, 1, channels)).rename("x")
    got = run(b, dw(x), {"x": np.ones((1, 1, channels), np.float32)})
    assert np.allclose(got.reshape(-1), [2.0, 3.0, 4.0])

    with pytest.raises(ValueError, match=r"\[k, 1, channels\]"):
        nn.DepthwiseConv1D(np.ones((1, 2, 2), np.float32))


# --- constants ---------------------------------------------------------------
def test_scale_and_softcap(b):
    x_np = np.array([[0.0, 30.0, -30.0, 1.0]], np.float32)
    x = b.input((1, 4)).rename("x")

    # A no-op factor must not add a node at all.
    assert nn.scale(x, 1.0) is x
    assert nn.shift(x, 0.0) is x
    assert nn.softcap(x, 0.0) is x

    got = run(b, nn.softcap(nn.scale(x, 2.0), 10.0), {"x": x_np})
    assert np.allclose(got, 10.0 * np.tanh(x_np * 2.0 / 10.0), atol=1e-4)


# --- naming / introspection ---------------------------------------------------
def test_parameter_paths_follow_the_attribute_tree(b):
    eye = np.eye(2, dtype=np.float32)

    class Block(nn.Module):
        def __init__(self):
            self.attn = nn.Linear(eye, np.zeros(2, np.float32))
            self.norm = nn.RMSNorm(np.ones(2, np.float32))
            self.ffn = nn.GatedMLP(eye, eye, eye)

        def forward(self, x):
            return self.ffn(self.norm(self.attn(x)))

    block = Block()
    # Names come from the builder, so they only exist once something is bound.
    block(b.input((1, 2)))

    assert [p for p, _ in block.named_parameters(b)] == [
        "attn/weight",
        "attn/bias",
        "norm/weight",
        "ffn/gate_proj/weight",
        "ffn/up_proj/weight",
        "ffn/down_proj/weight",
    ]
    assert list(block.state_dict(b)) == [p for p, _ in block.named_parameters(b)]
    for path, _ in block.named_parameters(b):
        assert b.has_param_named(path), path


def test_module_list_registers_indexed_children(b):
    eye = np.eye(2, dtype=np.float32)

    class Stack(nn.Module):
        def __init__(self, n):
            self.layers = nn.ModuleList([nn.Linear(eye) for _ in range(n)])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    stack = Stack(3)
    stack(b.input((1, 2)))
    assert [p for p, _ in stack.named_parameters(b)] == [
        "layers/0/weight",
        "layers/1/weight",
        "layers/2/weight",
    ]
    assert b.has_param_named("layers/2/weight")


def test_a_layer_applied_twice_keeps_one_identity(b):
    """Re-applying a layer must not rebind its weights."""
    lin = nn.Linear(np.eye(2, dtype=np.float32), name="fc")
    x = b.input((1, 2))
    y1 = lin(x)
    y2 = lin(y1)
    assert y1.id != y2.id
    # One parameter, bound once.
    assert sum(1 for _ in lin.named_parameters(b)) == 1
    assert b.has_param_named("fc/weight")


def test_an_unnamed_layer_binds_in_its_callers_scope(b):
    x = b.input((1, 2))
    with b.scope("block"):
        nn.Linear(np.eye(2, dtype=np.float32))(x)
    assert b.has_param_named("block/weight")


def test_two_unnamed_layers_in_one_scope_are_refused_not_numbered(b):
    x = b.input((1, 2))
    nn.Linear(np.eye(2, dtype=np.float32))(x)
    with pytest.raises(aion.AionError, match='two different weights are named "weight"') as info:
        nn.Linear(2 * np.eye(2, dtype=np.float32))(x)
    assert info.value.diagnostic is not None
    assert info.value.diagnostic.code == "WeightNameTaken"


def test_a_parameter_passed_to_two_layers_is_one_weight(b):
    embed = nn.Embedding(np.arange(6, dtype=np.float32).reshape(3, 2), name="embed")
    ids = b.input((1, 2), dtype=aion.int32)
    embed(ids)
    # A tied head: the embedding's Parameter, not its array, so one table.
    head = nn.Linear(embed.weight, name="lm_head")
    head(b.input((1, 2)))
    assert b.has_param_named("embed/weight")
    assert not b.has_param_named("lm_head/weight")
    tied, table = head.weight.binding(b), embed.weight.binding(b)
    assert tied is not None and table is not None
    assert tied.id == table.id


def test_cached_attention_reader_layer_has_no_kv_projections(b):
    # Gemma 4 shares one KV cache across a run of layers: the first projects K/V,
    # the rest only project Q and attend over it. Omitting k/v says so.
    eye = np.eye(2, dtype=np.float32)

    def attn(**kw: object) -> nn.Attention:
        return nn.Attention(
            eye, eye, heads=1, kv_heads=1, head_dim=2, scale=1.0, **kw  # type: ignore[arg-type]
        )

    writer = attn(k_proj=eye, v_proj=eye, name="w")
    reader = attn(name="r")

    x = b.input((1, 1, 2)).rename("x")
    q_w, k_w, v_w = writer.project(x)
    q_r, k_r, v_r = reader.project(x)

    assert k_w is not None and v_w is not None
    assert k_r is None and v_r is None
    assert q_r.shape == q_w.shape


def test_cached_attention_rejects_k_without_v():
    eye = np.eye(2, dtype=np.float32)
    with pytest.raises(ValueError, match="both k_proj and v_proj"):
        nn.Attention(eye, eye, k_proj=eye, heads=1, kv_heads=1, head_dim=2, scale=1.0)


def _rope_ref(x, pos, base):
    """Half-split RoPE on the last axis, written out rather than composed."""
    d = x.shape[-1]
    half = d // 2
    freqs = base ** (-2.0 * np.arange(half) / d)
    ang = pos[..., None] * freqs
    lo, hi = x[..., :half], x[..., half:]
    return np.concatenate(
        [lo * np.cos(ang) - hi * np.sin(ang), lo * np.sin(ang) + hi * np.cos(ang)],
        axis=-1,
    )


def test_axial_rope_rotates_each_half_by_its_own_axis(b):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((1, 4, 2, 8)).astype(np.float32)
    px = np.array([[0, 1, 2, 3]], np.int32)
    py = np.array([[5, 4, 3, 2]], np.int32)

    xv = b.input(x.shape, dtype=aion.float32).rename("x")
    pxv = b.input(px.shape, dtype=aion.int32).rename("px")
    pyv = b.input(py.shape, dtype=aion.int32).rename("py")
    out = nn.AxialRoPE(base_frequency=100.0).forward(xv, [pxv, pyv])
    got = run(b, out, {"x": x, "px": px, "py": py})

    want = np.concatenate(
        [_rope_ref(x[..., :4], px[..., None], 100.0),
         _rope_ref(x[..., 4:], py[..., None], 100.0)],
        axis=-1,
    )
    np.testing.assert_allclose(got, want, atol=2e-5)


def test_axial_rope_with_one_axis_is_plain_rope(b):
    rng = np.random.default_rng(4)
    x = rng.standard_normal((1, 3, 1, 6)).astype(np.float32)
    pos = np.array([[0, 2, 4]], np.int32)

    xv = b.input(x.shape, dtype=aion.float32).rename("x")
    pv = b.input(pos.shape, dtype=aion.int32).rename("p")
    out = nn.AxialRoPE(base_frequency=10000.0).forward(xv, [pv])
    got = run(b, out, {"x": x, "p": pos})
    np.testing.assert_allclose(got, _rope_ref(x, pos[..., None], 10000.0), atol=2e-5)


def test_axial_rope_rejects_an_uneven_split(b):
    xv = b.input((1, 2, 1, 6), dtype=aion.float32).rename("x")
    pv = b.input((1, 2), dtype=aion.int32).rename("p")
    with pytest.raises(ValueError):
        nn.AxialRoPE().forward(xv, [pv, pv, pv, pv])


def _relpos(heads=2, head_dim=2, time=3, seed=0):
    """A RelPosSelfAttention with random weights, plus the arrays it was built from."""
    rng = np.random.default_rng(seed)
    d = heads * head_dim
    w = {n: rng.standard_normal((d, d)).astype(np.float32) for n in "qkvo"}
    pos_emb = rng.standard_normal((heads, head_dim, 2 * time - 1)).astype(np.float32)
    bias = {n: rng.standard_normal((heads, head_dim)).astype(np.float32) for n in "uv"}
    layer = nn.RelPosSelfAttention(
        w["q"], w["k"], w["v"], w["o"], pos_emb, bias["u"], bias["v"],
        scale=head_dim ** -0.5, name="self_attn",
    )
    return layer, d


def test_relpos_self_attention_project_then_attend_equals_forward(b):
    """The split exists so a streaming encoder can prepend cached K/V in between;
    with nothing in between it must be exactly the one-shot path."""
    layer, d = _relpos()
    x = b.input((1, 3, d)).rename("x")

    whole = layer(x)
    split = layer.attend(*layer.project(x))

    feed = {"x": np.random.default_rng(1).standard_normal((1, 3, d)).astype(np.float32)}
    model = b.compile({"whole": whole, "split": split})
    session = model.session()
    try:
        got = session.run(feed)
    finally:
        model.close()
    np.testing.assert_array_equal(got["whole"], got["split"])


def test_relpos_self_attention_names_its_parameters(b):
    layer, d = _relpos()
    layer(b.input((1, 3, d)).rename("x"))

    for name in ("q_proj/weight", "k_proj/weight", "v_proj/weight", "o_proj/weight",
                 "pos_emb", "pos_bias_u", "pos_bias_v"):
        assert b.has_param_named(f"self_attn/{name}"), name


def test_relpos_self_attention_without_position_biases_has_none(b):
    """A model without `u`/`v` (Gemma's audio tower) leaves them out rather than
    passing zeros: no parameter, and no add in the graph."""
    rng = np.random.default_rng(0)
    w = {n: rng.standard_normal((4, 4)).astype(np.float32) for n in "qkvo"}
    pos_emb = rng.standard_normal((2, 2, 5)).astype(np.float32)
    layer = nn.RelPosSelfAttention(w["q"], w["k"], w["v"], w["o"], pos_emb, scale=0.5, name="self_attn")
    layer(b.input((1, 3, 4)).rename("x"))

    assert b.has_param_named("self_attn/pos_emb")
    assert not b.has_param_named("self_attn/pos_bias_u")
    assert not b.has_param_named("self_attn/pos_bias_v")


def test_relpos_self_attention_infers_head_geometry_from_pos_emb():
    layer, _ = _relpos(heads=3, head_dim=4)

    assert layer.heads == 3
    assert layer.head_dim == 4


@pytest.mark.parametrize("nt", [False, True])
def test_a_quantized_weight_blocks_the_way_its_reader_contracts(b, nt):
    # Nothing names an axis: the core picks the one the matmul contracts over (K).
    # Columns of very different magnitude tell: blocked along K, each block holds
    # one column and keeps it accurate; blocked any other way, the small columns
    # share a scale with the large ones and round to zero.
    rng = np.random.default_rng(2)
    scale = 10.0 ** (np.arange(64) % 4 - 2)  # per output column
    w = (rng.standard_normal((64, 64)) * scale).astype(np.float32)  # [K, N]
    x = rng.standard_normal((3, 64)).astype(np.float32)

    xi = b.input((3, 64)).rename("x")
    if nt:
        wi = b.param(np.ascontiguousarray(w.T), "w", dtype=aion.q8_0)  # [N, K]
        y = b.matmul(xi, wi.T)
    else:
        wi = b.param(w, "w", dtype=aion.q8_0)
        y = b.matmul(xi, wi)
    got = run(b, y, {"x": x})
    want = x @ w
    rel = np.abs(got - want).max(axis=0) / np.abs(want).max(axis=0)
    assert rel.max() < 0.15  # along any other axis the small columns are ~100% off


def test_a_quantized_weight_read_along_two_axes_is_rejected(b):
    w = b.param(np.ones((64, 64), dtype=np.float32), "w", dtype=aion.q8_0)
    x = b.input((1, 64)).rename("x")
    b.matmul(x, w)
    # The first reader fixed the axis, so the second fails where it is added.
    with pytest.raises(aion.AionError):
        b.matmul(x, w.T)


def _exact_in(dtype, shape, seed):
    """Values `dtype` (f16 / bf16) holds exactly, as float32, so every source form
    of them quantizes to the same bytes."""
    rng = np.random.default_rng(seed)
    v = (rng.standard_normal(shape) * 0.1).astype(np.float32)
    if dtype == "bf16":
        return (v.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)
    return v.astype(np.float16).astype(np.float32)


def _layer_outputs(ctx, w, table, x, ids):
    with aion.Builder(ctx=ctx) as bb:
        xi = bb.input(x.shape).rename("x")
        ii = bb.input(ids.shape, dtype=aion.int32).rename("ids")
        y = nn.Linear(w, dtype=aion.q8_0, name="fc")(xi)
        e = nn.Embedding(table, dtype=aion.q8_0, name="embed")(ii)
        model = bb.compile({"y": y, "e": e})
        session = model.session()
        try:
            return session.run({"x": x, "ids": ids})
        finally:
            model.close()


def test_a_quantized_weight_reads_the_same_from_any_host_layout(ctx, tmp_path):
    # A weight left for its ops to block is read where it lives: an f16 array, a
    # transposed (strided) view and a read-only memmap all give exactly what the
    # f32 values do.
    w = _exact_in("f16", (64, 96), 3)
    table = _exact_in("f16", (50, 64), 4)
    x = (np.random.default_rng(5).standard_normal((2, 96)) * 0.5).astype(np.float32)
    ids = np.array([[3, 7, 49]], dtype=np.int32)

    path = tmp_path / "w.bin"
    w.tofile(path)
    mapped = np.memmap(path, dtype=np.float32, mode="r", shape=w.shape)

    want = _layer_outputs(ctx, w, table, x, ids)
    for w_src, table_src in [
        (w.astype(np.float16), table.astype(np.float16)),
        (np.ascontiguousarray(w.T).T, np.asfortranarray(table)),
        (mapped, table),
    ]:
        got = _layer_outputs(ctx, w_src, table_src, x, ids)
        np.testing.assert_array_equal(want["y"], got["y"])
        np.testing.assert_array_equal(want["e"], got["e"])


def test_a_bfloat16_torch_weight_quantizes_like_its_values(ctx):
    torch = pytest.importorskip("torch")
    w = _exact_in("bf16", (64, 96), 6)
    table = _exact_in("bf16", (50, 64), 7)
    x = (np.random.default_rng(8).standard_normal((2, 96)) * 0.5).astype(np.float32)
    ids = np.array([[1, 2, 40]], dtype=np.int32)

    want = _layer_outputs(ctx, w, table, x, ids)
    # A PyTorch `[out, in]` bf16 checkpoint weight, bound as it is.
    w_torch = torch.from_numpy(w).to(torch.bfloat16)
    got = _layer_outputs(ctx, w_torch, torch.from_numpy(table).to(torch.bfloat16), x, ids)
    np.testing.assert_array_equal(want["y"], got["y"])
    np.testing.assert_array_equal(want["e"], got["e"])


def test_the_core_owns_a_viewed_weight_until_it_has_read_it(ctx):
    # A weight left for its ops to block is handed to the core as a DLPack managed
    # tensor: it outlives the caller's reference while pending, and is released the
    # moment it is quantized -- not when the builder closes, which would keep every
    # f32 source of a whole model alive at once.
    import gc
    import weakref

    w = _exact_in("f16", (32, 64), 9)
    x = np.ones((1, 64), dtype=np.float32)
    with aion.Builder(ctx=ctx) as bb:
        src = w.copy()
        alive = weakref.ref(src)
        wv = bb.param(src, "w", dtype=aion.q8_0)
        del src
        gc.collect()
        assert alive() is not None, "released before it was read"
        y = bb.matmul(bb.input(x.shape).rename("x"), wv.T)
        gc.collect()
        assert alive() is None, "still held after it was quantized"
        model = bb.compile({"y": y})
        session = model.session()
        try:
            got = session.run({"x": x})["y"]
        finally:
            model.close()
    want = _layer_outputs(ctx, w, _exact_in("f16", (4, 64), 1), x, np.zeros((1, 1), np.int32))["y"]
    np.testing.assert_array_equal(want, got)


def test_a_viewed_weight_nothing_reads_is_released_with_the_builder(ctx):
    import gc
    import weakref

    src = _exact_in("f16", (64, 32), 10)
    alive = weakref.ref(src)
    with aion.Builder(ctx=ctx) as bb:
        bb.param(src, "w", dtype=aion.q8_0)
        del src
        gc.collect()
        assert alive() is not None
    gc.collect()
    assert alive() is None

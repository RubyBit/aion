# SPDX-License-Identifier: Apache-2.0
"""Per-op parity for the Builder op wrappers added for converter migration.

Each test authors a tiny graph via the C-ABI Builder, compiles it, runs it, and
checks against a numpy reference. Ops needing large real-model shapes/oracles
(conv2d, stft/rfft, sequence_append)
are covered by the converter parity harnesses in Stage 4.
"""
from __future__ import annotations

import numpy as np
import pytest

import aion
from aion import Builder


@pytest.fixture
def ctx():
    c = aion.Context(thread_count=1)
    try:
        yield c
    finally:
        c.close()


def test_slice_concrete(ctx):
    with Builder(ctx) as b:
        x = b.input((4, 3)).rename("x")
        y = b.slice(x, (1, 0), (2, 3)).rename("y")
        m = b.compile({"y": y})
        s = m.session()
        xv = np.arange(12, dtype=np.float32).reshape(4, 3)
        assert np.allclose(s.run({"x": xv})["y"], xv[1:3, :])


def test_unsqueeze_squeeze_roundtrip(ctx):
    with Builder(ctx) as b:
        x = b.input((2, 4)).rename("x")
        y = b.squeeze(b.unsqueeze(x, 0), 0).rename("y")
        m = b.compile({"y": y})
        s = m.session()
        xv = np.arange(8, dtype=np.float32).reshape(2, 4)
        got = s.run({"x": xv})["y"]
        assert got.shape == (2, 4) and np.allclose(got, xv)


def test_shape_iota_dim_and_batched_gather(ctx):
    with Builder(ctx) as b:
        data = b.input((2, 4, 3)).rename("data")
        indices = b.input((2, 2), dtype=aion.int32).rename("indices")
        tokens = b.input((2, 4), dtype=aion.int32).rename("tokens")
        outputs = {
            "gathered": b.gather(data, indices, axis=1, batch_dims=1),
            "positions": b.iota(tokens, axis=1),
            "seq_len": b.dim(tokens, axis=1),
        }
        model = b.compile(outputs)
        session = model.session()

        data_value = np.arange(24, dtype=np.float32).reshape(2, 4, 3)
        indices_value = np.array([[3, 1], [0, 2]], dtype=np.int32)
        got = session.run({
            "data": data_value,
            "indices": indices_value,
            "tokens": np.zeros((2, 4), dtype=np.int32),
        })
        expected = np.stack([
            data_value[0, indices_value[0]],
            data_value[1, indices_value[1]],
        ])
        assert np.array_equal(got["gathered"], expected)
        assert np.array_equal(got["positions"], np.tile(np.arange(4, dtype=np.int32), (2, 1)))
        assert np.array_equal(got["seq_len"], np.array([4], dtype=np.int32))


def test_dynamic_batched_last_token_pooling_roundtrips_package(ctx, tmp_path):
    with Builder(ctx) as b:
        dynamic = {0: "batch", 1: "seq"}
        data = b.input((2, 4, 3), dynamic=dynamic).rename("data")
        tokens = b.input((2, 4), dtype=aion.int32, dynamic=dynamic).rename("tokens")
        mask = b.input((2, 4), dtype=aion.int32, dynamic=dynamic).rename("mask")
        lengths = b.reduce("sum", mask, axis=1)
        one = b.cast(b.constant(1.0), aion.int32)
        last = b.sub(lengths, one)
        pooled = b.squeeze(
            b.gather(data, b.unsqueeze(last, 1), axis=1, batch_dims=1),
            1,
        )
        path = tmp_path / "dynamic_pool.aion"
        b.export(str(path), {
            "pooled": pooled,
            "positions": b.iota(tokens, axis=1),
            "seq_len": b.dim(tokens, axis=1),
        })

    model = aion.load_model(str(path), thread_count=1)
    session = model.session()
    try:
        for batch, seq in ((1, 3), (3, 5)):
            data_value = np.arange(batch * seq * 3, dtype=np.float32).reshape(batch, seq, 3)
            lengths_value = np.arange(1, batch + 1, dtype=np.int32)
            lengths_value = np.minimum(lengths_value, seq)
            mask_value = (np.arange(seq)[None, :] < lengths_value[:, None]).astype(np.int32)
            got = session.run({
                "data": data_value,
                "tokens": np.zeros((batch, seq), dtype=np.int32),
                "mask": mask_value,
            })
            assert np.array_equal(got["pooled"], data_value[np.arange(batch), lengths_value - 1])
            assert np.array_equal(
                got["positions"],
                np.tile(np.arange(seq, dtype=np.int32), (batch, 1)),
            )
            assert np.array_equal(got["seq_len"], np.array([seq], dtype=np.int32))
    finally:
        model.close()


@pytest.mark.parametrize("op,fn", [
    ("eq", np.equal), ("ne", np.not_equal),
    ("lt", np.less), ("gt", np.greater),
    ("le", np.less_equal), ("ge", np.greater_equal),
])
def test_compare_i32(ctx, op, fn):
    with Builder(ctx) as b:
        a = b.input((2, 3), dtype=aion.int32).rename("a")
        c = b.input((2, 3), dtype=aion.int32).rename("c")
        y = b.compare(op, a, c).rename("y")
        m = b.compile({"y": y})
        s = m.session()
        av = np.array([[1, 5, 3], [4, 2, 6]], np.int32)
        cv = np.full((2, 3), 3, np.int32)
        got = s.run({"a": av, "c": cv})["y"]
        assert np.array_equal(got, fn(av, cv).astype(np.int32))


@pytest.mark.parametrize("method,pyfn", [
    ("mul", lambda x, v: x * v),
    ("sub", lambda x, v: x - v),
    ("div", lambda x, v: x / v),
])
def test_elemwise_suffix_broadcast(ctx, method, pyfn):
    with Builder(ctx) as b:
        x = b.input((2, 3)).rename("x")
        v = b.input((3,)).rename("v")
        y = getattr(b, method)(x, v).rename("y")
        m = b.compile({"y": y})
        s = m.session()
        xv = (np.arange(6, dtype=np.float32) + 1).reshape(2, 3)
        vv = np.array([1.0, 2.0, 4.0], np.float32)
        assert np.allclose(s.run({"x": xv, "v": vv})["y"], pyfn(xv, vv), atol=1e-6)

def test_general_right_aligned_broadcast(ctx):
    with Builder(ctx) as b:
        a = b.input((2, 1, 5)).rename("a")
        c = b.input((1, 3, 1)).rename("c")
        y = b.sub(a, c).rename("y")
        m = b.compile({"y": y})
        s = m.session()
        av = np.arange(10, dtype=np.float32).reshape(2, 1, 5)
        cv = np.array([[[1.0], [10.0], [100.0]]], dtype=np.float32)
        got = s.run({"a": av, "c": cv})["y"]
        assert got.shape == (2, 3, 5)
        assert np.array_equal(got, av - cv)


def test_reversed_scalar_i32_broadcast(ctx):
    with Builder(ctx) as b:
        scalar = b.input((1,), dtype=aion.int32).rename("scalar")
        values = b.input((2, 3), dtype=aion.int32).rename("values")
        quotient = b.div(scalar, values).rename("quotient")
        less = b.compare("lt", scalar, values).rename("less")
        m = b.compile({"quotient": quotient, "less": less})
        s = m.session()
        vv = np.array([[2, 0, -2], [5, -5, 1]], dtype=np.int32)
        got = s.run({"scalar": np.array([10], np.int32), "values": vv})
        expected = np.array([[5, 0, -5], [2, -2, 10]], dtype=np.int32)
        assert np.array_equal(got["quotient"], expected)
        assert np.array_equal(got["less"], (10 < vv).astype(np.int32))


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_float_compare_maximum_minimum_where(ctx, dtype):
    with Builder(ctx) as b:
        a = b.input((2, 3), dtype=dtype).rename("a")
        c = b.input((3,), dtype=dtype).rename("c")
        less = b.compare("lt", a, c)
        outputs = {
            "less": less.rename("less"),
            "max": b.maximum(a, c).rename("max"),
            "min": b.minimum(a, c).rename("min"),
            "where": b.where(less, a, c).rename("where"),
        }
        m = b.compile(outputs)
        s = m.session()
        av = np.array([[-1.5, 2.0, 3.0], [4.0, -5.0, 0.5]], dtype)
        cv = np.array([0.0, 2.0, -3.0], dtype)
        got = s.run({"a": av, "c": cv})
        assert np.array_equal(got["less"], (av < cv).astype(np.int32))
        assert np.array_equal(got["max"], np.maximum(av, cv))
        assert np.array_equal(got["min"], np.minimum(av, cv))
        assert np.array_equal(got["where"], np.where(av < cv, av, cv))


@pytest.mark.parametrize("dtype", [np.float32, np.float16, np.int32])
@pytest.mark.parametrize("op,fn", [("sum", np.sum), ("max", np.max), ("min", np.min), ("mean", np.mean)])
def test_reduce_every_axis(ctx, op, fn, dtype):
    if op == "mean" and dtype == np.int32:
        pytest.skip("mean takes floats only")
    with Builder(ctx) as b:
        x = b.input((3, 4, 5), dtype=dtype).rename("x")
        outputs = {f"axis{a}": b.reduce(op, x, axis=a).rename(f"axis{a}") for a in (0, 1, 2)}
        outputs["all"] = b.reduce(op, x).rename("all")
        got = b.compile(outputs).session().run(
            {"x": (np.arange(60) % 17 - 8).reshape(3, 4, 5).astype(dtype)})
    xv = (np.arange(60) % 17 - 8).reshape(3, 4, 5).astype(np.float64)
    for a in (0, 1, 2):
        assert np.allclose(got[f"axis{a}"], fn(xv, axis=a), rtol=1e-3)
    assert np.allclose(got["all"], fn(xv), rtol=1e-3)


@pytest.mark.parametrize("dtype", [np.float32, np.float16, np.int32, np.int8])
@pytest.mark.parametrize("perm", [(1, 0, 2), (0, 2, 1), (2, 0, 1), (2, 1, 0)])
def test_permute(ctx, perm, dtype):
    with Builder(ctx) as b:
        x = b.input((3, 34, 35), dtype=dtype).rename("x")
        got = b.compile({"y": b.permute(x, perm).rename("y")}).session().run(
            {"x": (np.arange(3 * 34 * 35) % 101).reshape(3, 34, 35).astype(dtype)})
    xv = (np.arange(3 * 34 * 35) % 101).reshape(3, 34, 35).astype(dtype)
    assert np.array_equal(got["y"], np.transpose(xv, perm))


@pytest.mark.parametrize("dtype", [np.float32, np.float16, np.int32, np.int8])
@pytest.mark.parametrize("mode,numpy_mode", [("zero", "constant"), ("reflect", "reflect")])
@pytest.mark.parametrize("before,after", [((1, 0, 2), (0, 2, 3)), ((0, 3, 0), (0, 0, 0)), ((2, 1, 1), (1, 2, 0))])
def test_pad(ctx, before, after, mode, numpy_mode, dtype):
    with Builder(ctx) as b:
        x = b.input((3, 5, 4), dtype=dtype).rename("x")
        got = b.compile({"y": b.pad(x, before, after, mode).rename("y")}).session().run(
            {"x": np.arange(60).reshape(3, 5, 4).astype(dtype)})
    xv = np.arange(60).reshape(3, 5, 4).astype(dtype)
    assert np.array_equal(got["y"], np.pad(xv, list(zip(before, after)), mode=numpy_mode))


@pytest.mark.parametrize("dims", [(0, 1), (-1, -2), (2, 0), (1, 1)])
def test_transpose_swaps_two_axes_as_numpy_swapaxes(ctx, dims):
    xv = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    with Builder(ctx) as b:
        x = b.input((2, 3, 4)).rename("x")
        got = b.compile({"y": x.transpose(*dims).rename("y")}).session().run({"x": xv})
    assert np.array_equal(got["y"], np.swapaxes(xv, *dims))


def test_transpose_rejects_an_axis_out_of_range(ctx):
    with Builder(ctx) as b:
        x = b.input((2, 3)).rename("x")
        with pytest.raises(ValueError):
            x.transpose(0, 2)


def test_reflect_pad_must_stay_inside_the_axis(ctx):
    with Builder(ctx) as b:
        x = b.input((3, 4)).rename("x")
        with pytest.raises(aion.AionError):
            b.pad(x, (0, 4), (0, 0), "reflect")


def test_reduce_rejects_an_unknown_op(ctx):
    with Builder(ctx) as b:
        x = b.input((3,)).rename("x")
        with pytest.raises(ValueError, match="reduce op must be one of"):
            b.reduce("prod", x)


@pytest.mark.parametrize("op,fn", [
    ("exp", np.exp), ("abs", np.abs), ("sin", np.sin), ("cos", np.cos),
    ("round", np.round), ("floor", np.floor),
])
def test_math_unary(ctx, op, fn):
    with Builder(ctx) as b:
        x = b.input((7,)).rename("x")
        y = getattr(x, op)().rename("y")
        m = b.compile({"y": y})
        s = m.session()
        xv = np.array([-3.0, -1.5, -0.25, 0.0, 0.5, 2.5, 9.0], np.float32)
        assert np.allclose(s.run({"x": xv})["y"], fn(xv), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("src,dst", [
    (np.float32, np.int32), (np.int32, np.float16), (np.float16, np.int32),
    (np.float32, np.float32),
])
def test_cast_between_any_scalar_dtypes(ctx, src, dst):
    with Builder(ctx) as b:
        x = b.input((6,), dtype=src).rename("x")
        y = b.cast(x, dst).rename("y")
        m = b.compile({"y": y})
        s = m.session()
        xv = np.array([2.5, -2.5, 1.25, -0.5, 7.0, 0.0]).astype(src)
        got = s.run({"x": xv})["y"]
        assert got.dtype == dst and np.array_equal(got, xv.astype(dst))


def test_copy(ctx):
    with Builder(ctx) as b:
        x = b.input((2, 3)).rename("x")
        y = b.copy(x).rename("y")
        m = b.compile({"y": y})
        s = m.session()
        xv = np.arange(6, dtype=np.float32).reshape(2, 3)
        assert np.allclose(s.run({"x": xv})["y"], xv)


def test_conv1d(ctx):
    # Aion conv1d: x [..., L, C_in], w [K, C_in/groups, C_out], channels last.
    with Builder(ctx) as b:
        x = b.input((1, 5, 1)).rename("x")
        w = b.param(np.array([[[1.0]], [[0.0]], [[-1.0]]], dtype=np.float32))  # [K=3, Cin=1, Cout=1]
        y = b.conv1d(x, w).rename("y")
        m = b.compile({"y": y})
        s = m.session()
        xv = np.arange(5, dtype=np.float32).reshape(1, 5, 1)
        got = s.run({"x": xv})["y"]
        # cross-correlation with [1,0,-1]: out[l] = x[l] - x[l+2]
        ref = np.array([[[0.0 - 2.0], [1.0 - 3.0], [2.0 - 4.0]]], np.float32)
        assert got.shape == (1, 3, 1) and np.allclose(got, ref)


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_max_pool2d_ceil_negative_values(ctx, dtype):
    with Builder(ctx) as b:
        x = b.input((1, 3, 3, 1), dtype=aion.float32 if dtype == np.float32 else aion.float16).rename("x")
        y = b.max_pool2d(x, 2, 2, stride_h=2, stride_w=2, ceil_mode=True)
        with b.compile({"y": y}) as model:
            session = model.session()
            values = -np.arange(1, 10, dtype=dtype).reshape(1, 3, 3, 1)
            np.testing.assert_array_equal(session.run({"x": values})["y"], values[:, ::2, ::2, :])


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("include_pad,counts", [
    # Windows of 2x2 by strides of 2, one element of padding on top and on the left.
    (True, [[4, 4], [4, 4]]),
    (False, [[1, 2], [2, 4]]),
])
def test_avg_pool2d_padding(ctx, dtype, include_pad, counts):
    with Builder(ctx) as b:
        x = b.input((1, 3, 3, 1), dtype=dtype).rename("x")
        y = b.avg_pool2d(x, 2, 2, stride_h=2, stride_w=2, pad_top=1, pad_left=1, count_include_pad=include_pad)
        with b.compile({"y": y}) as model:
            values = np.arange(1, 10, dtype=dtype).reshape(1, 3, 3, 1)
            sums = np.array([[1, 2 + 3], [4 + 7, 5 + 6 + 8 + 9]], np.float32)
            want = (sums / counts).astype(dtype).reshape(1, 2, 2, 1)
            np.testing.assert_array_equal(model.session().run({"x": values})["y"], want)


def test_avg_pool2d_ceil_mode_counts_no_element_past_the_input(ctx):
    with Builder(ctx) as b:
        x = b.input((1, 3, 3, 1)).rename("x")
        y = b.avg_pool2d(x, 2, 2, stride_h=2, stride_w=2, ceil_mode=True)
        with b.compile({"y": y}) as model:
            values = np.arange(1, 10, dtype=np.float32).reshape(1, 3, 3, 1)
            want = np.array([[3, 4.5], [7.5, 9]], np.float32).reshape(1, 2, 2, 1)
            np.testing.assert_array_equal(model.session().run({"x": values})["y"], want)


def test_pool2d_window_that_misses_the_input(ctx):
    # Taps at rows -4 and 4 of a two-row input.
    window = dict(dilation_h=8, pad_top=4, pad_bottom=4)
    with Builder(ctx) as b:
        x = b.input((1, 2, 3, 1)).rename("x")
        outputs = {"max": b.max_pool2d(x, 2, 1, **window), "avg": b.avg_pool2d(x, 2, 1, **window)}
        with b.compile(outputs) as model:
            got = model.session().run({"x": np.ones((1, 2, 3, 1), np.float32)})
            assert (got["max"][0, 0] == -np.inf).all() and (got["avg"][0, 0] == 0).all()


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("axis", [0, 1, 2, -1])
def test_softmax_argmax_topk_over_any_axis(ctx, axis, dtype):
    with Builder(ctx) as b:
        x = b.input((3, 4, 5), dtype=dtype).rename("x")
        values, indices = b.topk(x, 2, axis)
        outputs = {"softmax": b.softmax(x, axis), "argmax": b.argmax(x, axis), "values": values, "indices": indices}
        with b.compile(outputs) as model:
            xv = (np.random.default_rng(0).permutation(60).reshape(3, 4, 5) / 8).astype(dtype)
            got = model.session().run({"x": xv})
            exp = np.exp(xv.astype(np.float64))
            order = np.argsort(-xv, axis).take([0, 1], axis)
            np.testing.assert_allclose(got["softmax"], exp / exp.sum(axis, keepdims=True), atol=1e-3)
            np.testing.assert_array_equal(got["argmax"], xv.argmax(axis))
            np.testing.assert_array_equal(got["indices"], order)
            np.testing.assert_array_equal(got["values"], np.take_along_axis(xv, order, axis))


@pytest.mark.parametrize("shape,axis", [((6, 5), 0), ((6, 5), 1), ((2, 6, 3), 1)])
def test_gather_i32_keeps_every_bit(ctx, shape, axis):
    with Builder(ctx) as b:
        data = b.input(shape, dtype=np.int32).rename("data")
        idx = b.input((2, 2), dtype=np.int32).rename("idx")
        with b.compile({"y": b.gather(data, idx, axis=axis)}) as model:
            # Past 2^24, where a trip through f32 would lose the low bits.
            xv = (np.arange(np.prod(shape), dtype=np.int32) + 2**30 + 1).reshape(shape)
            iv = np.array([[1, 4], [0, 1]], np.int32)
            np.testing.assert_array_equal(model.session().run({"data": xv, "idx": iv})["y"], np.take(xv, iv, axis))


@pytest.mark.parametrize("dtype", [np.float32, np.float16, np.int32])
@pytest.mark.parametrize("shape,idx_shape,axis,batch_dims", [
    ((9,), (4,), 0, 0),             # single elements
    ((9, 5), (3,), 0, 0),           # rows
    ((4, 9, 5), (2, 2), 1, 0),      # the same slices of an interior axis
    ((4, 9), (4, 3), 1, 1),         # elements chosen per batch
])
def test_scatter_writes_where_gather_reads(ctx, shape, idx_shape, axis, batch_dims, dtype):
    r = np.random.default_rng(3)
    data = r.integers(-1000, 1000, shape).astype(dtype)
    picks = [r.permutation(shape[axis])[:np.prod(idx_shape[batch_dims:])] for _ in range(int(np.prod(idx_shape[:batch_dims])))]
    idx = np.array(picks, np.int32).reshape(idx_shape)
    upd_shape = shape[:axis] + idx_shape[batch_dims:] + shape[axis + 1:]
    upd = r.integers(-1000, 1000, upd_shape).astype(dtype)
    with Builder(ctx) as b:
        x = b.input(shape, dtype=dtype).rename("x")
        i = b.input(idx_shape, dtype=np.int32).rename("i")
        u = b.input(upd_shape, dtype=dtype).rename("u")
        y = b.scatter(x, i, u, axis=axis, batch_dims=batch_dims)
        with b.compile({"y": y, "back": b.gather(y, i, axis=axis, batch_dims=batch_dims)}) as model:
            got = model.session().run({"x": data, "i": idx - shape[axis], "u": upd})  # negative counts from the end
            want = data.copy()
            for lead in np.ndindex(*shape[:axis]):
                want[lead][idx[lead[:batch_dims]]] = upd[lead]
            np.testing.assert_array_equal(got["y"], want)
            np.testing.assert_array_equal(got["back"], upd)


def test_scatter_leaves_data_that_is_read_again(ctx):
    with Builder(ctx) as b:
        x = b.input((3,)).rename("x")
        i = b.input((1,), dtype=np.int32).rename("i")
        u = b.input((1,)).rename("u")
        t = x + x
        w = b.param(np.array([5, 6, 7], np.float32), name="w")
        with b.compile({"y": b.scatter(t, i, u), "t": t, "w": b.scatter(w, i, u)}) as model:
            session = model.session()
            for at in range(3):  # a weight is the same again on the next run
                got = session.run({"x": np.array([1, 2, 3], np.float32), "i": np.array([at], np.int32), "u": np.array([99], np.float32)})
                for name, data in (("y", [2, 4, 6]), ("w", [5, 6, 7])):
                    want = np.array(data, np.float32)
                    want[at] = 99
                    np.testing.assert_array_equal(got[name], want)
                np.testing.assert_array_equal(got["t"], [2, 4, 6])


def test_scatter_in_a_loop_starts_from_the_same_outer_value_every_trip(ctx):
    with Builder(ctx) as b:
        k = b.input((1,), dtype=np.int32).rename("k")
        total = b.input((3,)).rename("total")
        one = b.input((1,), dtype=np.int32).rename("one")
        x = b.input((3,)).rename("x")
        outer = x + x
        b.begin_region()
        marked = b.scatter(outer, k, b.cast(k + one, np.float32))
        body = b.end_region([k + one, total + marked])
        _, out = b.loop([k, total], body, 3)
        with b.compile({"out": out}) as model:
            got = model.session().run({
                "k": np.zeros(1, np.int32), "total": np.zeros(3, np.float32),
                "one": np.ones(1, np.int32), "x": np.array([10, 20, 30], np.float32)})["out"]
            # [1, 40, 60] + [20, 2, 60] + [20, 40, 3]
            np.testing.assert_array_equal(got, [41, 82, 123])


@pytest.mark.parametrize("transposed", [False, True])
def test_export_after_a_run_writes_the_same_file(ctx, tmp_path, transposed):
    r = np.random.default_rng(4)
    with Builder(ctx) as b:
        x = b.input((2, 64)).rename("x")
        w = b.param(r.standard_normal((48, 64) if transposed else (64, 48)).astype(np.float32), name="w", dtype=aion.q8_0)
        bias = b.param(r.standard_normal(48).astype(np.float32), name="bias")
        outputs = {"y": x @ (w.T if transposed else w) + bias}
        b.export(str(tmp_path / "before.aion"), outputs)
        with b.compile(outputs) as model:
            session = model.session()
            xv = r.standard_normal((2, 64)).astype(np.float32)
            first = session.run({"x": xv})["y"].copy()
            b.export(str(tmp_path / "after.aion"), outputs)
            # The model runs on as it was.
            np.testing.assert_array_equal(session.run({"x": xv})["y"], first)
    assert (tmp_path / "after.aion").read_bytes() == (tmp_path / "before.aion").read_bytes()


# One row takes the matvec, and many the packed GEMM, over B's rows and its columns.
@pytest.mark.parametrize("rows", [1, 3, 40])
@pytest.mark.parametrize("transposed", [False, True])
def test_matmul_f16(ctx, rows, transposed):
    r = np.random.default_rng(1)
    av = r.standard_normal((rows, 70)).astype(np.float16)
    wv = r.standard_normal((45, 70) if transposed else (70, 45)).astype(np.float16)
    with Builder(ctx) as b:
        a = b.input(av.shape, dtype=np.float16).rename("a")
        w = b.input(wv.shape, dtype=np.float16).rename("w")
        with b.compile({"y": b.matmul(a, w.transpose(0, 1) if transposed else w)}) as model:
            got = model.session().run({"a": av, "w": wv})["y"]
            want = av.astype(np.float32) @ (wv.T if transposed else wv).astype(np.float32)
            assert got.dtype == np.float16
            np.testing.assert_allclose(got, want, atol=0.03)


def test_validation_diagnostic_survives_builder_destruction(ctx):
    from aion.errors import AionError

    with pytest.raises(AionError) as raised:
        with Builder(ctx) as b:
            x = b.input((3, 3)).rename("x")
            b.max_pool2d(x, 2, 2)
    error = raised.value
    assert error.diagnostic is not None
    assert error.diagnostic.phase == "validation"
    assert error.diagnostic.operation == "Pool2D"
    assert error.diagnostic.code == "RankMismatch"
    assert "input[0]" in error.message
    # Op attributes are reflected off the op union rather than hand-written per
    # op, so the field names are the op's own.
    assert "kernel_h=2" in error.message
    assert "ceil_mode=false" in error.message


def test_diagnostic_message_names_the_failing_entry_point(ctx):
    from aion.errors import AionError

    with pytest.raises(AionError) as raised:
        with Builder(ctx) as b:
            b.max_pool2d(b.input((3, 3)).rename("x"), 2, 2)
    message = raised.value.message
    assert message.startswith("builder_op: ")
    # The core labels the call site; the binding must not label it again.
    assert message.count("builder_op") == 1


def _attention_reference(q, k, v, rel, zero, bias, scale, cap, window):
    """Attention's documented score, one (head, query) at a time, in float64."""
    _, tq, hq, _ = q.shape
    _, t, hkv, _ = k.shape
    left, right = window
    out = np.zeros(q.shape[:3] + (v.shape[3],))
    for h in range(hq):
        g = h // (hq // hkv)
        for i in range(tq):
            pos = t - tq + i
            keys = range(max(0, pos - left), min(t, pos + 1 + right))
            s = []
            for j in keys:
                x = float(q[0, i, h] @ k[0, j, g])
                if rel is not None and 0 <= zero + j - pos < rel.shape[3]:
                    x += rel[0, h, i, zero + j - pos]
                x *= scale
                if cap > 0:
                    x = cap * np.tanh(x / cap)
                if bias is not None:
                    x += bias[0, h % bias.shape[1], i, j]
                s.append(x)
            w = np.exp(np.array(s) - max(s))
            out[0, i, h] = (w / w.sum()) @ v[0, list(keys), g]
    return out


@pytest.mark.parametrize("tq", [6, 2])
@pytest.mark.parametrize("cap", [0.0, 3.0])
@pytest.mark.parametrize("left", [2, 99])
def test_attention_rel_and_bias_match_numpy(ctx, tq, cap, left):
    """`rel` joins the score inside the scale at `zero + key - query`, a table
    narrower than the window adds nothing past its edge, the soft cap follows,
    then `bias`; queries default to the last keys."""
    rng = np.random.default_rng(tq * 100 + left)
    t, hq, hkv, d, p_len, zero = 6, 4, 2, 8, 5, 3
    q = rng.standard_normal((1, tq, hq, d)).astype(np.float32)
    k = rng.standard_normal((1, t, hkv, d)).astype(np.float32)
    v = rng.standard_normal((1, t, hkv, d)).astype(np.float32)
    rel = rng.standard_normal((1, hq, tq, p_len)).astype(np.float32)
    bias = rng.standard_normal((1, hq, tq, t)).astype(np.float32)
    window = aion.AttentionWindow.sliding(left)
    with Builder(ctx) as b:
        ins = {n: b.input(x.shape).rename(n) for n, x in (("q", q), ("k", k), ("v", v), ("rel", rel), ("bias", bias))}
        y = b.attention(ins["q"], ins["k"], ins["v"], rel=ins["rel"], rel_zero_index=zero, bias=ins["bias"],
                        scale=0.4, window=window, attn_logits_soft_cap=cap)
        m = b.compile({"y": y})
        got = m.session().run({"q": q, "k": k, "v": v, "rel": rel, "bias": bias})["y"]
    want = _attention_reference(q, k, v, rel, zero, bias, 0.4, cap, (left, 0))
    np.testing.assert_allclose(got, want, atol=2e-5)

# SPDX-License-Identifier: Apache-2.0
"""A free axis stays free through every op.

Each graph is authored at one length and run at others, against the same graph
authored at exactly that length.
"""
from __future__ import annotations

import numpy as np
import pytest

import aion
from aion import Builder
from aion.dim import Dim

rng = np.random.default_rng(0)


def weight(*shape):
    return np.random.default_rng(sum(shape)).standard_normal(shape).astype(np.float32)


def last_step(b, x):
    batch, steps, width = x.dims
    return b.slice(x, (0, steps - 1, 0), (batch, 1, width))


def patches(b, x):
    batch, height, width, channels = x.dims
    return b.reshape(x, (batch, height * width, channels))


def merge_frames(b, x):
    batch, steps, width = x.dims
    return b.reshape(x, (batch, steps // 4, 4 * width))


def pad_to_multiple(b, x):
    batch, steps, width = x.dims
    padded = b.pad(x, (0, 0, 0), (0, 3, 0))
    return b.slice(padded, (0, 0, 0), (batch, (steps + 3) // 4 * 4, width))


def heads(b, x):
    """Split the last axis in two: what fails if an earlier op froze an axis."""
    return b.reshape(x, (*x.dims[:-1], 2, x.shape[-1] // 2))


# name: (graph, input shapes where a string is a free axis, text of the output's lengths, lengths to run at)
CASES = {
    "conv same": (lambda b, x: heads(b, b.conv1d(x, b.param(weight(3, 4, 4)), pad_left=1, pad_right=1)),
                  [(1, "T", 4)], "(1, T, 2, 2)", (1, 5, 8, 12)),
    "conv stride": (lambda b, x: heads(b, b.conv1d(x, b.param(weight(3, 4, 4)), stride=2, pad_left=1, pad_right=1)),
                    [(1, "T", 4)], "(1, (T + 1) // 2, 2, 2)", (1, 5, 8, 13)),
    "conv stacked": (lambda b, x: b.conv1d(b.conv1d(x, b.param(weight(3, 4, 4)), stride=2), b.param(weight(2, 4, 4)), stride=2),
                     [(1, "T", 4)], None, (5, 8, 9, 10, 23)),
    "causal conv": (lambda b, x: heads(b, b.conv1d(b.pad(x, (0, 4, 0), (0, 0, 0)), b.param(weight(3, 4, 4)), dilation=2)),
                    [(1, "T", 4)], "(1, T, 2, 2)", (1, 7, 8, 9)),
    "conv2d": (lambda b, x: heads(b, b.conv2d(x, b.param(weight(3, 2, 4, 4)), stride_h=2)),
               [(1, "H", "W", 4)], "(1, (H - 1) // 2, W - 1, 2, 2)", ((3, 2), (8, 5), (9, 9))),
    "max pool": (lambda b, x: heads(b, b.max_pool2d(x, 2, 3, stride_h=2)),
                 [(1, "H", "W", 4)], "(1, H // 2, W - 2, 2, 2)", ((3, 3), (8, 5), (9, 9))),
    "ceil pool": (lambda b, x: heads(b, b.avg_pool2d(x, 3, 3, stride_h=2, stride_w=2, pad_top=1, pad_bottom=1, pad_left=1, pad_right=1, ceil_mode=True)),
                  [(1, "H", "W", 4)], None, ((3, 3), (8, 5), (9, 10), (2, 1))),
    "pad": (lambda b, x: heads(b, b.pad(x, (0, 2, 0), (0, 1, 0))), [(1, "T", 4)], "(1, T + 3, 2, 2)", (1, 5, 12)),
    "stft": (lambda b, x: b.reshape(s := b.stft(x, b.param(np.hanning(16).astype("f4")), n_fft=16, hop_length=4, center=True),
                                    (1, 1, *s.dims[1:])),
             [(1, "T")], "(1, 1, (T + 4) // 4, 18)", (16, 33, 64)),
    "concat along": (lambda b, x, y: heads(b, b.concat([x, y, x], axis=1)), [(1, "T", 4), (1, "S", 4)], "(1, T + (T + S), 2, 2)",
                     ((1, 1), (5, 2), (9, 9))),
    "concat beside": (lambda b, x, y: heads(b, b.concat([x, y], axis=2)), [(1, "T", 4), (1, "T", 2)], "(1, T, 2, 3)", (1, 5, 12)),
    "self similarity": (lambda b, x: b.unsqueeze(x @ b.transpose(x, 1, 2), 1), [(1, "T", 4)], "(1, 1, T, T)", (1, 5, 12)),
    "last step": (last_step, [("B", "T", 4)], "(B, 1, 4)", ((1, 1), (2, 5), (1, 12))),
    "patches": (patches, [("B", "H", "W", 4)], "(B, H * W, 4)", ((1, 1, 1), (2, 5, 3), (1, 12, 7))),
    "merge frames": (merge_frames, [(1, "T", 4)], "(1, T // 4, 16)", (4, 8, 24)),
    "pad to multiple": (pad_to_multiple, [(1, "T", 4)], "(1, (T + 3) // 4 * 4, 4)", (1, 4, 5, 12)),
    "broadcast": (lambda b, x, y: heads(b, x + y), [(1, "T", 4), (1, "S", 4)], "(1, max(T, S), 2, 2)", ((1, 5), (5, 1), (7, 7))),
    "squeeze": (lambda b, x: b.squeeze(x), [(1, "T", 4)], "(T, 4)", (1, 5)),
}


def build(b, case, shapes):
    inputs = []
    for name, shape in zip("xyz", shapes):
        dynamic = {i: d for i, d in enumerate(shape) if isinstance(d, str)}
        concrete = [16 if isinstance(d, str) else d for d in shape]
        inputs.append(b.input(concrete, dynamic=dynamic).rename(name))
    return case[0](b, *inputs)


@pytest.mark.parametrize("name", CASES)
def test_authored_once_runs_at_every_length(name, tmp_path):
    case = CASES[name]
    symbols = list(dict.fromkeys(d for shape in case[1] for d in shape if isinstance(d, str)))
    path = str(tmp_path / "m.aion")
    with aion.Context(thread_count=1) as ctx:
        with Builder(ctx) as b:
            y = build(b, case, case[1])
            if case[2] is not None:
                assert str(y.dims) == case[2]
            compiled = b.compile({"out": y})
            b.export(path, {"out": y})
        sessions = [compiled.session(), aion.load_model(path, thread_count=1).session()]
        for lengths in case[3]:
            at = dict(zip(symbols, np.atleast_1d(lengths)))
            shapes = [[int(at.get(d, d)) if isinstance(d, str) else d for d in shape] for shape in case[1]]
            feed = {n: rng.standard_normal(s).astype(np.float32) for n, s in zip("xyz", shapes)}
            with Builder(ctx) as b:
                fixed = build(b, case, shapes)
                assert all(isinstance(d, int) for d in fixed.dims)
                want = b.compile({"out": fixed}).session().run(feed)["out"]
            if name == "squeeze":
                want = np.reshape(want, (shapes[0][1], 4))  # a fixed 1 is dropped, a free one is not
            for session in sessions:
                got = np.asarray(session.run(feed)["out"])
                assert got.shape == np.asarray(want).shape, (name, lengths)
                np.testing.assert_array_equal(got, want)


def test_a_length_that_does_not_divide_fails_the_run():
    with Builder() as b:
        x = b.input((1, 8, 4), dynamic={1: "T"}).rename("x")
        session = b.compile({"y": merge_frames(b, x)}).session()
    with pytest.raises(aion.AionError):
        session.run({"x": np.zeros((1, 6, 4), np.float32)})
    assert session.run({"x": np.zeros((1, 12, 4), np.float32)})["y"].shape == (1, 3, 16)


def test_arithmetic():
    with Builder() as b, Builder() as other:
        x = b.input((3, 8), dynamic={0: "B", 1: "T"})
        batch, steps = x.dims
        assert steps == "T" and steps != batch and steps != 8 and steps.size == 8
        assert (steps + 2 - 2) == steps
        assert [str(d) for d in (2 * steps, 10 - steps, 16 // steps, (steps + 1) // 2 * batch, steps.max(9))] == [
            "T * 2", "10 - T", "16 // T", "B * ((T + 1) // 2)", "max(T, 9)"]
        assert (steps - steps, type(steps * 0)) == (0, int)
        assert {steps: 1}["T"] == 1
        with pytest.raises(TypeError):
            int(steps)
        with pytest.raises(TypeError):
            steps * 1.5
        with pytest.raises(aion.AionError):
            steps - 9
        with pytest.raises(aion.AionError):
            steps // 0
        with pytest.raises(ValueError, match="another Builder"):
            other.reshape(other.input((8,)), (steps,))
        assert isinstance(steps, Dim)

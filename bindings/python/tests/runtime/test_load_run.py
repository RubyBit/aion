# SPDX-License-Identifier: Apache-2.0
"""Load a synthetic `.aion` package and run it through the Zig runtime."""
from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

import aion


def test_load_model_introspection_and_run(tiny_model):
    with aion.Context(thread_count=1) as ctx:
        with aion.Model.load(ctx, str(tiny_model.path)) as m:
            s = m.session()
            in_names = m.input_names()
            out_names = m.output_names()
            assert len(in_names) == m.input_count()
            assert len(out_names) == m.output_count()
            assert in_names == ["x"]
            assert out_names == ["y"]
            # A python-authored package must run through the Zig runtime and
            # produce the reference result (authoring/format lockstep guard).
            out = s.run({"x": tiny_model.x})["y"]
            expected = tiny_model.x @ tiny_model.w
            assert out.shape == expected.shape
            np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)


def test_load_model_q8_weights_run(tiny_q8_model):
    # q8_0-quantized weights authored via the C-ABI Builder must load and execute;
    # quantization error bounds the comparison (this is the q8 layout canary).
    with aion.Context(thread_count=1) as ctx:
        with aion.Model.load(ctx, str(tiny_q8_model.path)) as m:
            s = m.session()
            out = s.run({"x": tiny_q8_model.x})["y"]
            expected = tiny_q8_model.x @ tiny_q8_model.w
            np.testing.assert_allclose(out, expected, rtol=5e-2, atol=5e-2)


def test_output_handles_are_snapshots_of_their_run(tiny_model):
    # An output handle names one run's value. It used to share a host buffer with
    # every other fetch of that output, so it silently changed to whatever the next
    # fetch copied in (Silero's cached `prob` handle read one value forever).
    w = tiny_model.w
    x1 = tiny_model.x
    x2 = (x1 * -3.0 + 1.0).astype(np.float32)
    with aion.Context(thread_count=1) as ctx:
        with aion.Model.load(ctx, str(tiny_model.path)) as m:
            s = m.session()
            s.run({"x": x1})
            first = s.output_tensor("y")
            s.run({"x": x2})  # fetches `y` again internally
            second = s.output_tensor("y")
            np.testing.assert_allclose(first.numpy(), x1 @ w, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(second.numpy(), x2 @ w, rtol=1e-6, atol=1e-6)
            first.close()
            second.close()


def test_sessions_share_a_model_and_keep_their_own_outputs(tiny_model):
    with aion.Context(thread_count=1) as ctx:
        with aion.Model.load(ctx, str(tiny_model.path)) as m:
            x1 = tiny_model.x
            x2 = (tiny_model.x * 2.0).astype(np.float32)
            with m.session() as a, m.session() as b:
                ya = a.run({"x": x1})["y"]
                yb = b.run({"x": x2})["y"]
                np.testing.assert_allclose(ya, x1 @ tiny_model.w, rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(yb, x2 @ tiny_model.w, rtol=1e-5, atol=1e-5)
                # Each session's last output is its own.
                with a.output_tensor("y") as t:
                    np.testing.assert_allclose(t.numpy(), ya)


@pytest.mark.parametrize("thread_count,lanes", [(4, 2), (2, 1)])
def test_sessions_run_on_several_threads_at_once(tiny_model, thread_count, lanes):
    # Each thread runs its own session of one model (calls release the GIL); every
    # result is the one a lone run gives, whether runs take turns on one lane or
    # execute side by side on several.
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng(7)
    xs = [rng.standard_normal(tiny_model.x.shape).astype(np.float32) for _ in range(6)]
    with aion.Context(thread_count=thread_count, lanes=lanes) as ctx:
        with aion.Model.load(ctx, str(tiny_model.path)) as m:

            def work(x: np.ndarray) -> bool:
                with m.session() as s:
                    for _ in range(50):
                        y = s.run({"x": x})["y"]
                        np.testing.assert_allclose(y, x @ tiny_model.w, rtol=1e-5, atol=1e-5)
                return True

            with ThreadPoolExecutor(max_workers=len(xs)) as pool:
                assert all(pool.map(work, xs))


def test_closing_the_model_first_leaves_its_sessions_running(tiny_model):
    with aion.Context(thread_count=1) as ctx:
        m = aion.Model.load(ctx, str(tiny_model.path))
        s = m.session()
        m.close()
        with pytest.raises(RuntimeError):
            m.session()
        y = s.run({"x": tiny_model.x})["y"]
        np.testing.assert_allclose(y, tiny_model.x @ tiny_model.w, rtol=1e-5, atol=1e-5)
        s.close()


def test_errors_name_the_failing_call_and_carry_a_diagnostic(tiny_model):
    from aion._ffi.runtime import model_name

    with aion.Context(thread_count=1) as ctx:
        with aion.Model.load(ctx, str(tiny_model.path)) as m:
            s = m.session()
            with pytest.raises(aion.AionError) as info:
                s.run({"nope": np.zeros((1, 1), np.float32)})
            assert info.value.message.startswith("session_run: ")
            assert info.value.diagnostic is not None and info.value.diagnostic.code == "UnknownInput"
            # The next failure carries its own message, nothing of the last one.
            with pytest.raises(aion.AionError) as info:
                model_name(m.ptr, "input", 5)
            assert info.value.message == "model_input_name: index 5, but there are 1"
            assert info.value.diagnostic is None


def test_specs_say_which_axes_are_free(tmp_path):
    path = str(tmp_path / "free.aion")
    with aion.Context(thread_count=1) as ctx:
        with aion.Builder(ctx) as b:
            x = b.input((1, 8, 2), dynamic={1: "T"}).rename("x")
            y = b.conv1d(x, b.param(np.ones((1, 2, 2), np.float32)), stride=2)
            b.export(path, {"y": y})
        with aion.Model.load(ctx, path) as model:
            assert [s.shape for s in model.input_specs()] == [(1, "T", 2)]
            assert [s.shape for s in model.output_specs()] == [(1, "(T + 1) // 2", 2)]


@pytest.mark.parametrize("aligned", [True, False])
def test_load_from_memory(tiny_model, aligned):
    data = tiny_model.path.read_bytes()
    room = np.zeros(len(data) + 128, np.uint8)
    start = -room.ctypes.data % 64 + (0 if aligned else 1)
    room[start : start + len(data)] = np.frombuffer(data, np.uint8)
    source = room[start : start + len(data)]
    held = weakref.ref(source)
    with aion.Context(thread_count=1) as ctx:
        model = aion.Model.load(ctx, source)
        del source
        gc.collect()
        # In place, the model keeps the buffer alive; a copy lets it go at once.
        assert (held() is not None) == aligned
        with model.session() as session, aion.Model.load(ctx, str(tiny_model.path)) as want, want.session() as expected:
            name = model.input_names()[0]
            got = session.run({name: tiny_model.x})
            for key, value in expected.run({name: tiny_model.x}).items():
                np.testing.assert_array_equal(np.asarray(got[key]), np.asarray(value))
        model.close()
        gc.collect()
        assert held() is None

        with pytest.raises(aion.AionError):
            aion.Model.load(ctx, b"not a model")

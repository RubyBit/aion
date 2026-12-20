# SPDX-License-Identifier: Apache-2.0
"""DLPack both ways: host data read where it lives (weights, run inputs), and
outputs exported without a copy."""
from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

import aion
from conftest import output_of

torch = pytest.importorskip("torch")


@pytest.fixture()
def ctx():
    with aion.Context(thread_count=1) as c:
        yield c


def _weights(ctx, *items, dtype=None, shape=None):
    """Each of `items` bound as a weight and read back as an output."""
    return [output_of(ctx, data, dtype=dtype, shape=shape).tolist() for data in items]


# --- in: any DLPack exporter, read where it lives -----------------------------


def test_torch_bf16_reads_in_place_everywhere(ctx):
    src = torch.arange(6, dtype=torch.float32).reshape(2, 3).to(torch.bfloat16)
    assert _weights(ctx, src) == [[[0, 1, 2], [3, 4, 5]]]  # bfloat16 binds as float32
    assert _weights(ctx, src.T, dtype=aion.float16) == [[[0, 3], [1, 4], [2, 5]]]  # strided
    with aion.Builder(ctx) as b:  # quantized: read once the matmul fixes its axis
        x = b.input((1, 64)).rename("x")
        w = b.param(torch.ones(64, 32, dtype=torch.bfloat16), "w", dtype=aion.q8_0)
        model = b.compile({"y": x @ w})
    with model.session() as s:
        out = s.run({"x": torch.ones(1, 64, dtype=torch.bfloat16)})["y"]  # a run reads it too
        assert out.shape == (1, 32) and np.allclose(out, 64.0, rtol=1e-3)
    model.close()


def test_numpy_defaults_narrow_to_aion_dtypes(ctx):
    assert _weights(ctx, np.array([0.5, 1.5])) == [[0.5, 1.5]]  # float64 -> float32
    t = output_of(ctx, np.array([[1, 2]], dtype=np.int64))
    assert t.dtype == aion.int32 and t.tolist() == [[1, 2]]
    with aion.Builder(ctx) as b:  # does not fit: an error, never wrapped
        with pytest.raises(aion.AionError):
            b.param(np.array([1 << 40], dtype=np.int64), "big")


def test_int_data_converts_into_a_float_weight(ctx):
    assert _weights(ctx, np.arange(3), dtype=aion.float32) == [[0.0, 1.0, 2.0]]
    assert _weights(ctx, [1, 2], dtype=aion.float16) == [[1.0, 2.0]]


def test_shape_reshapes_or_broadcasts_one_element(ctx):
    assert _weights(ctx, np.float32(3.0), torch.tensor([7.0]), shape=(2, 2)) == [
        [[3.0, 3.0], [3.0, 3.0]],
        [[7.0, 7.0], [7.0, 7.0]],
    ]
    assert _weights(ctx, np.arange(4, dtype=np.float32), shape=(2, 2)) == [[[0, 1], [2, 3]]]
    with aion.Builder(ctx) as b:
        with pytest.raises(ValueError, match="expected shape"):
            b.param(np.zeros(4, np.float32), "w", shape=(3,))


def test_device_arrays_are_refused_up_front(ctx):
    class OnCuda:
        def __dlpack__(self, **_):  # pragma: no cover - must not be reached
            raise AssertionError("exported before the device check")

        def __dlpack_device__(self):
            return (2, 0)

    with aion.Builder(ctx) as b:
        with pytest.raises(ValueError, match="CUDA"):
            b.param(OnCuda(), "w")


def test_protocol_type_matches_exporters(ctx):
    assert isinstance(np.zeros(1), aion.SupportsDLPack)
    assert isinstance(torch.zeros(1), aion.SupportsDLPack)
    with output_of(ctx, [1.0]) as t:
        assert isinstance(t, aion.SupportsDLPack)
    assert not isinstance([1.0], aion.SupportsDLPack)


def test_a_weight_already_in_its_dtype_is_borrowed_not_copied(ctx):
    for arr in (np.ones((2, 2), np.float32), torch.ones(2, 2)):
        with aion.Builder(ctx) as b:
            w = b.param(arr, "w")
            arr[0, 0] = 9.0  # the owner's write shows through: the same bytes
            model = b.compile({"out": w + w})
        with model.session() as s:
            assert s.run()["out"].tolist() == [[18.0, 2.0], [2.0, 2.0]]
        model.close()


def test_a_borrowed_weight_lives_as_long_as_its_builder_or_a_model_needs_it(ctx):
    # Reshaped, so the core gets a view of ours: it keeps it alive the same way.
    for shape in (None, (2, 2)):
        arr = np.arange(4, dtype=np.float32)
        alive = weakref.ref(arr)
        b = aion.Builder(ctx)
        w = b.param(arr, "w", shape=shape)
        model = b.compile({"out": w + w})
        del arr
        b.close()
        gc.collect()
        assert alive() is not None  # the model still reads it
        with model.session() as s:
            assert np.array_equal(s.run()["out"].ravel(), [0.0, 2.0, 4.0, 6.0])
        model.close()
        gc.collect()
        assert alive() is None  # the last holder handed it back


def test_a_weight_that_needs_converting_is_copied_once(ctx):
    # float64, transposed, bfloat16: converted at bind time, so a later write does not show.
    for data in (np.ones(3), np.ones((3, 2), np.float32).T, torch.ones(3, dtype=torch.bfloat16)):
        with aion.Builder(ctx) as b:
            w = b.param(data, "w")
            data[0] = 5
            model = b.compile({"out": w})
        with model.session() as s:
            s.run(outputs=())
            assert np.asarray(s.output_tensor("out").tolist()).flat[0] == 1.0
        model.close()


def test_a_failed_bind_leaves_the_data_with_its_owner(ctx):
    arr = np.ones(4, np.float32)
    alive = weakref.ref(arr)
    with aion.Builder(ctx) as b:
        b.param(arr, "w")
        with pytest.raises(aion.AionError):
            b.param(arr, "")  # an empty name is refused
    del arr
    gc.collect()
    assert alive() is None


# --- out: an output's bytes, shared, read-only, never copied -------------------


def test_numpy_and_torch_view_an_output_without_copying(ctx):
    t = output_of(ctx, [[1.0, 2.0], [3.0, 4.0]])
    a = np.from_dlpack(t)
    b = np.from_dlpack(t)
    assert a.shape == (2, 2) and a.dtype == np.float32
    assert a.ctypes.data == b.ctypes.data  # the same bytes, no copy
    assert not a.flags.writeable
    assert torch.from_dlpack(t).tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert t.__dlpack_device__() == (1, 0)
    t.close()


def test_an_export_outlives_the_tensor(ctx):
    t = output_of(ctx, [1.0, 2.0, 3.0])
    view = np.from_dlpack(t)
    t.close()
    assert view.tolist() == [1.0, 2.0, 3.0]


def test_copy_true_exports_private_bytes(ctx):
    with output_of(ctx, [1, 2, 3]) as t:
        a = np.from_dlpack(t)
        b = np.from_dlpack(t, copy=True)
        assert b.tolist() == [1, 2, 3] and b.flags.writeable
        assert a.ctypes.data != b.ctypes.data


def test_an_unconsumed_capsule_frees_its_export(ctx):
    with output_of(ctx, [1.0]) as t:
        for _ in range(3):
            capsule = t.__dlpack__(max_version=(1, 3))
            del capsule  # the capsule's destructor runs the deleter


def test_exports_refuse_what_they_cannot_share(ctx):
    with output_of(ctx, [1.0]) as t:
        with pytest.raises(BufferError, match="versioned"):
            t.__dlpack__()
    with output_of(ctx, [0.5] * 32, dtype=aion.q8_0, shape=(32, 1)) as q:
        with pytest.raises(aion.AionError):
            np.from_dlpack(q)

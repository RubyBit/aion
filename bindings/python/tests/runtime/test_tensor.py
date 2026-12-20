# SPDX-License-Identifier: Apache-2.0
"""A model's outputs as Python data: the only `aion.Tensor` there is."""
from __future__ import annotations

import sys

import numpy as np
import pytest

import aion
from conftest import output_of


@pytest.fixture()
def ctx():
    with aion.Context(thread_count=1) as c:
        yield c


def test_a_tensor_is_only_ever_a_model_output():
    with pytest.raises(TypeError, match="model output"):
        aion.Tensor()


def test_an_output_reads_back_as_python_numbers(ctx):
    with output_of(ctx, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]) as t:
        assert t.shape == (2, 3) and t.ndim == 2 and t.numel() == 6
        assert t.dtype == aion.float32
        assert t.tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    with output_of(ctx, 42.5) as t:  # rank 0 data is one element, shape (1,)
        assert t.shape == (1,)
        assert t.item() == pytest.approx(42.5)


def test_item_needs_exactly_one_element(ctx):
    with output_of(ctx, [1.0, 2.0]) as t:
        with pytest.raises(ValueError, match="requires one element"):
            t.item()


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (aion.float32, [1.25, -2.0]),
        (aion.float16, [1.5, -2.25]),
        (aion.int8, [-7, 100]),
        (aion.int32, [42, -1 << 20]),
    ],
)
def test_every_scalar_dtype_reads_back(ctx, dtype, values):
    with output_of(ctx, values, dtype=dtype) as t:
        assert t.dtype == dtype
        assert t.tolist() == values
        assert t.numpy().tolist() == values


@pytest.mark.parametrize("dtype", [aion.float16, aion.int8])
def test_reading_back_needs_no_numpy(ctx, monkeypatch, dtype):
    monkeypatch.setitem(sys.modules, "numpy", None)  # `import numpy` now fails
    with output_of(ctx, [1, 2], dtype=dtype) as t:
        assert t.tolist() == [1, 2]


def test_numpy_copies_out(ctx):
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    with output_of(ctx, arr) as t:
        out = t.numpy()
        assert out.dtype == np.float32 and out.shape == (2, 3)
        assert np.array_equal(out, arr)
        out[0, 0] = 9.0  # a copy: the tensor is unchanged
        assert t.numpy()[0, 0] == 0.0


def test_a_quantized_output_has_no_python_values(ctx):
    with output_of(ctx, np.ones((32, 1), np.float32), dtype=aion.q8_0) as t:
        assert t.dtype == aion.q8_0
        with pytest.raises(NotImplementedError, match="q8_0"):
            t.tolist()
        with pytest.raises(NotImplementedError, match="q8_0"):
            t.numpy()


def test_repr_uses_the_dtype_name(ctx):
    with output_of(ctx, [1.0], dtype=aion.float16) as t:
        assert "dtype=float16" in repr(t)
    assert "closed" in repr(t)


@pytest.mark.parametrize(
    ("numpy_dtype", "expected"),
    [
        (np.float32, aion.float32),
        (np.dtype(np.float16), aion.float16),
        (np.int8, aion.int8),
        (np.dtype(np.int32), aion.int32),
    ],
)
def test_numpy_dtypes_name_aion_dtypes(numpy_dtype, expected):
    assert aion.normalize_dtype(numpy_dtype) == expected


def test_dtype_strings_and_raw_ordinals_are_rejected():
    with pytest.raises(TypeError, match="dtype strings are not supported"):
        aion.normalize_dtype("f16")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="raw dtype ordinals are not supported"):
        aion.normalize_dtype(1)  # type: ignore[arg-type]

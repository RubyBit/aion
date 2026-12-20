# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import numpy as np
import pytest

import aion
from aion.device import _device_to_str, _normalize_device
from aion.enums import AionDeviceKind


def _gpu_ctx_or_skip() -> aion.Context:
    """A single-GPU context, or skip if this build/machine has no usable GPU.

    Mirrors the Zig `test_api_gpu.zig` skip-on-`BackendUnavailable` pattern:
    a CPU-only build or a headless machine both surface as AION_UNSUPPORTED.
    """
    try:
        return aion.Context.gpu()
    except aion.AionError as e:
        pytest.skip(f"no usable GPU (build/adapter): {e}")


# --- Pure-Python device normalization (no native calls) ----------------------

def test_normalize_device_variants():
    cpu = int(AionDeviceKind.AION_DEVICE_CPU)
    gpu = int(AionDeviceKind.AION_DEVICE_GPU)
    assert _normalize_device(None) == (cpu, 0)
    assert _normalize_device("cpu") == (cpu, 0)
    assert _normalize_device("gpu") == (gpu, 0)
    assert _normalize_device("gpu:2") == (gpu, 2)
    assert _normalize_device(("gpu", 3)) == (gpu, 3)
    assert _normalize_device(AionDeviceKind.AION_DEVICE_GPU) == (gpu, 0)


def test_normalize_device_errors():
    with pytest.raises(ValueError):
        _normalize_device("cuda")
    with pytest.raises(ValueError):
        _normalize_device("gpu:-1")


def test_device_to_str():
    assert _device_to_str(int(AionDeviceKind.AION_DEVICE_CPU), 0) == "cpu"
    assert _device_to_str(int(AionDeviceKind.AION_DEVICE_GPU), 2) == "gpu:2"


# --- GPU-path behavior (skipped without a usable GPU) ------------------------

def test_model_on_gpu_matches_cpu(tiny_model):
    """Host tensors in, host snapshots out: a GPU model reads the same inputs and
    hands back the same outputs as the CPU one."""
    with aion.Context(thread_count=1) as cpu_ctx:
        with aion.Model.load(cpu_ctx, str(tiny_model.path)) as m_cpu:
            cpu_ins = m_cpu.input_names()
            cpu_outs = m_cpu.output_names()
            with m_cpu.session() as s_cpu:
                want = s_cpu.run({"x": tiny_model.x})["y"]

    ctx = _gpu_ctx_or_skip()
    with ctx:
        with aion.Model.load(ctx, str(tiny_model.path), device="gpu") as m_gpu:
            assert m_gpu.input_names() == cpu_ins
            assert m_gpu.output_names() == cpu_outs
            with m_gpu.session() as s_gpu:
                got = s_gpu.run({"x": tiny_model.x})["y"]
    np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-3)


def test_gpu_adapters_index_opens_that_adapter():
    try:
        adapters = aion.gpu_adapters()
    except aion.AionError as e:
        pytest.skip(f"no GPU runtime: {e}")
    usable = [a for a in adapters if a.supported]
    if not usable:
        pytest.skip("no adapter aion can run on")
    for a in adapters:
        assert isinstance(a.backend, aion.AionGpuBackend)
        assert isinstance(a.kind, aion.AionGpuAdapterKind)
        assert a.name
    ctx = aion.Context(thread_count=1, gpus=[aion.GpuOptions(adapter_index=usable[0].index)])
    ctx.close()

# SPDX-License-Identifier: Apache-2.0
"""Context lifecycle + the process-wide default context."""
from __future__ import annotations

import importlib

import pytest

import aion
import aion.context as context_module


def test_context_create_destroy():
    with aion.Context(thread_count=1):
        pass


def test_gpu_context_without_runtime_package_says_what_to_install(monkeypatch):
    import aion._gpu_runtime as gpu_runtime

    real_import = gpu_runtime.importlib.import_module

    def no_aion_wgpu(name, *args, **kwargs):
        if name == "aion_wgpu":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(gpu_runtime.importlib, "import_module", no_aion_wgpu)

    with pytest.raises(aion.AionError, match=r"install `aion-engine\[gpu\]`") as info:
        aion.Context.gpu(thread_count=1)
    assert info.value.status == aion.AionStatus.AION_UNSUPPORTED


def test_context_close_auto_closes_live_children(tiny_model):
    ctx = aion.Context(thread_count=1)
    m = aion.Model.load(ctx, str(tiny_model.path))
    s = m.session()
    s.run({"x": tiny_model.x}, outputs=())
    t = s.output_tensor("y")
    b = aion.Builder(ctx)
    # Should not raise even though its children are still live.
    ctx.close()
    assert all(child._closed for child in (t, s, m, b))


def test_children_closed_after_their_context_leave_it_alone(tiny_model, monkeypatch):
    # At interpreter exit the garbage collector clears the context's weak set of
    # children before finalizers run, so the context can close first. Its teardown
    # freed everything a child points at, so a child closed after it must not call
    # into the library at all.
    ctx = aion.Context(thread_count=1)
    m = aion.Model.load(ctx, str(tiny_model.path))
    s = m.session()
    s.run({"x": tiny_model.x}, outputs=())
    y = s.output_tensor("y")
    b = aion.Builder(ctx)
    ctx._children.clear()
    ctx.close()

    calls = []
    for module, name in (("tensor", "destroy_tensor"), ("model", "destroy_model"), ("builder", "destroy_builder")):
        monkeypatch.setattr(importlib.import_module(f"aion.{module}"), name, lambda handle, name=name: calls.append(name))
    for child in (y, m, b):
        child.close()
        child.__del__()
    assert calls == []


def test_load_model_uses_default_context_when_thread_count_omitted(tiny_model_path):
    aion.reset_default_context()
    try:
        with aion.load_model(str(tiny_model_path)) as m:
            with aion.Builder() as b:
                # Both should use the shared default context.
                assert m.context is b.context
    finally:
        aion.reset_default_context()


def test_default_context_thread_count_from_env(monkeypatch):
    aion.reset_default_context()
    monkeypatch.setenv("AION_DEFAULT_THREAD_COUNT", "1")
    try:
        with aion.Builder() as b:
            assert b.context is aion.get_default_context()
    finally:
        aion.reset_default_context()


def test_default_context_invalid_thread_env_raises(monkeypatch):
    aion.reset_default_context()
    monkeypatch.setenv("AION_DEFAULT_THREAD_COUNT", "nope")
    with pytest.raises(ValueError, match=r"must be an integer"):
        aion.Builder()
    aion.reset_default_context()

# SPDX-License-Identifier: Apache-2.0
"""Typed façade for context, model, and tensor C ABI operations."""
from __future__ import annotations

import os
from collections.abc import Buffer, Sequence
from typing import Any, Literal

from ..device import GpuOptions, normalize_gpu_backend, normalize_gpu_power
from ..enums import AionDType
from ._raw import ffi, lib
from .dlpack import HostView, lend
from .handles import ContextHandle, ModelHandle, SessionHandle, TensorHandle
from .status import raise_for_status


def create_context(thread_count: int, lanes: int, gpus: Sequence[GpuOptions]) -> ContextHandle:
    count = len(gpus)
    c_gpus = ffi.NULL if count == 0 else ffi.new("AionGpuOptions[]", count)
    for i, gpu in enumerate(gpus):
        if not isinstance(gpu, GpuOptions):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"gpus[{i}] must be a GpuOptions, got {type(gpu).__name__}")
        c_gpus[i].power = normalize_gpu_power(gpu.power)
        c_gpus[i].backend = normalize_gpu_backend(gpu.backend)
        c_gpus[i].adapter_index = -1 if gpu.adapter_index is None else int(gpu.adapter_index)
    out = ffi.new("AionContext**")
    status = lib.aion_context_create(int(thread_count), int(lanes), c_gpus, count, out)
    raise_for_status(status)
    return ContextHandle(out[0])


def destroy_context(ctx: ContextHandle) -> None:
    lib.aion_context_destroy(ctx.raw)


def load_model(
    ctx: ContextHandle,
    source: str | Buffer,
    *,
    device_kind: int | None,
    device_index: int,
    cache_capacity: int | None,
    growable: bool,
    initial_cache_capacity: int,
    auto_positions: bool,
    plan_cache_budget_bytes: int | None,
) -> ModelHandle:
    out = ffi.new("AionModel**")
    opts = ffi.new("AionLoadModelOptions*")
    opts.auto_init_inputs = 1
    opts.auto_positions = 1 if auto_positions else 0
    if device_kind is not None:
        opts.device_kind = int(device_kind)
        opts.device_index = int(device_index)
    if cache_capacity is not None and int(cache_capacity) > 0:
        opts.cache_capacity_tokens = int(cache_capacity)
        if growable:
            opts.cache_growable = 1
            opts.cache_initial_capacity_tokens = int(initial_cache_capacity)
    if plan_cache_budget_bytes is not None:
        opts.plan_cache_budget_bytes = int(plan_cache_budget_bytes)
    if isinstance(source, str):
        c_path = ffi.new("char[]", source.encode("utf-8"))
        load = lib.aion_model_load_path_absolute if os.path.isabs(source) else lib.aion_model_load_path
        status = load(ctx.raw, c_path, opts, out)
    else:
        data = ffi.from_buffer("uint8_t[]", source)
        status = lib.aion_model_load_bytes(ctx.raw, data, len(data), *lend(data), opts, out)
    raise_for_status(status)
    return ModelHandle(out[0])


def destroy_model(model: ModelHandle) -> None:
    lib.aion_model_destroy(model.raw)


def model_count(model: ModelHandle, kind: Literal["input", "output"]) -> int:
    fn = lib.aion_model_input_count if kind == "input" else lib.aion_model_output_count
    return int(fn(model.raw))


def model_name(
    model: ModelHandle,
    kind: Literal["input", "output"],
    index: int,
) -> str:
    fn = lib.aion_model_input_name if kind == "input" else lib.aion_model_output_name
    out_len = ffi.new("size_t*")
    status = fn(model.raw, int(index), ffi.NULL, 0, out_len)
    raise_for_status(status)
    size = int(out_len[0])
    if size <= 0:
        return ""
    buf = ffi.new("char[]", size + 1)
    status = fn(model.raw, int(index), buf, size + 1, out_len)
    raise_for_status(status)
    return ffi.string(buf).decode("utf-8", errors="replace")


def model_dtype(
    model: ModelHandle,
    kind: Literal["input", "output"],
    index: int,
) -> AionDType:
    fn = lib.aion_model_input_dtype if kind == "input" else lib.aion_model_output_dtype
    out = ffi.new("AionDType*")
    status = fn(model.raw, int(index), out)
    raise_for_status(status)
    return AionDType(int(out[0]))


def model_shape(
    model: ModelHandle,
    kind: Literal["input", "output"],
    index: int,
) -> tuple[int | str, ...]:
    rank_of = lib.aion_model_input_rank if kind == "input" else lib.aion_model_output_rank
    dims_of = lib.aion_model_input_dims if kind == "input" else lib.aion_model_output_dims
    rank = ffi.new("size_t*")
    raise_for_status(rank_of(model.raw, int(index), rank))
    dims = ffi.new("AionDim[]", int(rank[0]))
    raise_for_status(dims_of(model.raw, int(index), dims, len(dims)))
    return tuple(int(d.size) if d.formula == 0 else _dim_text(model, d) for d in dims)


def _dim_text(model: ModelHandle, dim: Any) -> str:
    out_len = ffi.new("size_t*")
    raise_for_status(lib.aion_model_dim_text(model.raw, dim, ffi.NULL, 0, out_len))
    buf = ffi.new("char[]", int(out_len[0]) + 1)
    raise_for_status(lib.aion_model_dim_text(model.raw, dim, buf, len(buf), out_len))
    return ffi.string(buf).decode("utf-8")


def create_session(model: ModelHandle) -> SessionHandle:
    out = ffi.new("AionSession**")
    status = lib.aion_session_create(model.raw, out)
    raise_for_status(status)
    return SessionHandle(out[0])


def destroy_session(session: SessionHandle) -> None:
    lib.aion_session_destroy(session.raw)


def set_state_input_policy(
    session: SessionHandle,
    name: str,
    *,
    kind: Literal["growable", "rolling"],
    initial_capacity: int = 0,
    max_capacity: int = 0,
    growth_numerator: int = 0,
    growth_denominator: int = 0,
    retained_history: int = 0,
) -> None:
    policy = 1 if kind == "growable" else 2
    status = lib.aion_session_set_state_input_policy(
        session.raw,
        ffi.new("char[]", name.encode("utf-8")),
        policy,
        int(initial_capacity),
        int(growth_numerator),
        int(growth_denominator),
        int(max_capacity),
        int(retained_history),
    )
    raise_for_status(status)


def model_output_is_state(model: ModelHandle, index: int) -> bool:
    out = ffi.new("uint8_t*")
    status = lib.aion_model_output_is_state(model.raw, int(index), out)
    raise_for_status(status)
    return bool(out[0])


def session_position(session: SessionHandle) -> int:
    out = ffi.new("uint64_t*")
    status = lib.aion_session_position(session.raw, out)
    raise_for_status(status)
    return int(out[0])


def set_session_position(session: SessionHandle, tokens: int) -> None:
    status = lib.aion_session_set_position(session.raw, int(tokens))
    raise_for_status(status)


def run_session(session: SessionHandle, inputs: Sequence[tuple[str, HostView]]) -> None:
    """Run on `inputs`, each a name and a view the run reads only during the call."""
    arr = ffi.new("AionInput[]", len(inputs))
    names: list[Any] = []  # alive until the call returns
    for i, (name, view) in enumerate(inputs):
        names.append(ffi.new("char[]", name.encode("utf-8")))
        arr[i].name = names[-1]
        arr[i].view = view.ptr[0]
    status = lib.aion_session_run(session.raw, arr, len(inputs))
    raise_for_status(status)


def set_session_state(session: SessionHandle, name: str, view: HostView) -> None:
    """Set the value state input `name` starts the next run from, copied in."""
    status = lib.aion_session_set_state(session.raw, ffi.new("char[]", name.encode("utf-8")), view.ptr)
    raise_for_status(status)


def reset_session_state(session: SessionHandle) -> None:
    status = lib.aion_session_reset_state(session.raw)
    raise_for_status(status)


def session_output_tensor(
    session: SessionHandle, name: str
) -> TensorHandle:
    out = ffi.new("AionTensor**")
    status = lib.aion_session_output_tensor(
        session.raw, ffi.new("char[]", name.encode("utf-8")), out
    )
    raise_for_status(status)
    return TensorHandle(out[0])


def destroy_tensor(tensor: TensorHandle) -> None:
    lib.aion_tensor_destroy(tensor.raw)


def tensor_dtype(tensor: TensorHandle) -> AionDType:
    return AionDType(int(lib.aion_tensor_dtype(tensor.raw)))


def tensor_shape(tensor: TensorHandle) -> tuple[int, ...]:
    rank = int(lib.aion_tensor_rank(tensor.raw))
    if rank == 0:
        return ()
    dims = ffi.new("size_t[]", rank)
    status = lib.aion_tensor_shape(tensor.raw, dims, rank)
    raise_for_status(status)
    return tuple(int(dims[i]) for i in range(rank))


def read_view(tensor: TensorHandle, target: HostView) -> None:
    """Copy `tensor` out into host memory of the same shape."""
    if target.read_only:
        raise ValueError("cannot read a tensor into read-only memory")
    status = lib.aion_tensor_read(tensor.raw, target.ptr)
    raise_for_status(status)


def tensor_to_dlpack(tensor: TensorHandle) -> Any:
    """The tensor's bytes as a read-only `DLManagedTensorVersioned*`, shared, not
    copied; whoever ends up owning it calls its deleter once."""
    out = ffi.new("DLManagedTensorVersioned**")
    status = lib.aion_tensor_to_dlpack(tensor.raw, out)
    raise_for_status(status)
    return out[0]


__all__ = [
    "create_context",
    "create_session",
    "destroy_context",
    "destroy_model",
    "destroy_session",
    "destroy_tensor",
    "load_model",
    "model_count",
    "model_dtype",
    "model_name",
    "model_output_is_state",
    "model_shape",
    "read_view",
    "reset_session_state",
    "run_session",
    "session_output_tensor",
    "session_position",
    "set_session_position",
    "set_session_state",
    "set_state_input_policy",
    "tensor_dtype",
    "tensor_shape",
    "tensor_to_dlpack",
]

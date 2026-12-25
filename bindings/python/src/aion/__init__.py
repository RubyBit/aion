# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Buffer

from . import nn
from .builder import Builder, TensorRef
from .context import Context, get_default_context, reset_default_context
from .device import DeviceLike, GpuAdapter, GpuOptions, _gpu_adapter_from_device
from .dtype import float16, float32, int8, int32, normalize_dtype, q8_0
from .errors import AionError
from .model import Model, Session, TensorSpec
from .tensor import Tensor
from .types import AttentionWindow, SupportsDLPack
from ._trace import InputSpec, compile, export, spec
from .enums import AionDeviceKind, AionDType, AionGpuAdapterKind, AionGpuBackend, AionGpuPower, AionStatus
from ._gpu_runtime import gpu_adapters

__all__ = [
    "AttentionWindow",
    "AionDType",
    "AionDeviceKind",
    "AionError",
    "AionGpuAdapterKind",
    "AionGpuBackend",
    "AionGpuPower",
    "AionStatus",
    "Builder",
    "Context",
    "GpuAdapter",
    "GpuOptions",
    "InputSpec",
    "Model",
    "Session",
    "TensorSpec",
    "SupportsDLPack",
    "Tensor",
    "TensorRef",
    "compile",
    "export",
    "float16",
    "gpu_adapters",
    "float32",
    "int8",
    "int32",
    "load_model",
    "nn",
    "normalize_dtype",
    "q8_0",
    "reset_default_context",
    "spec",
]

# Python package version (may be independent of the core runtime version).
__version__ = "0.0.8"


def load_model(
    source: str | Buffer,
    *,
    thread_count: int | None = None,
    lanes: int = 1,
    device: DeviceLike = None,
    adapter_index: int | None = None,
    power: str = "high",
    backend: str = "any",
    cache_capacity: int | None = None,
    growable: bool = False,
    initial_cache_capacity: int = 8,
    auto_positions: bool = True,
    plan_cache_budget_bytes: int | None = None,
) -> Model:
    """Convenience helper for loading models (open sessions on the result).

    - `source` is an ``.aion`` file's path, or a buffer that holds one (see `Model.load`).

    - If `device` is None/`"cpu"`: CPU. With `thread_count` and `lanes` left at
      their defaults, the process-wide default Context is used; otherwise a
      dedicated Context (see `Context` for `lanes`).
    - If `device` selects a GPU, a dedicated single-GPU Context is created and the
      model loaded onto it. Because that context registers exactly one GPU, the
      device index names the **physical adapter**:
        * ``device="gpu"``      -> pick by `power` (default ``"high"`` = discrete)
        * ``device="gpu:1"``    -> physical adapter 1 (integrated/discrete order
          is what wgpu enumerates; use to pick between them)
        * ``adapter_index=N``   -> equivalent explicit form
      For multiple GPUs registered on one context, build `Context(gpus=[...])`
      yourself and use `Model.load(ctx, path, device="gpu:i")` (registry index).
    - `cache_capacity` / `growable` / `initial_cache_capacity` / `auto_positions`
      configure role-declared state (see `Model.load`): the runtime
      allocates/zeros KV-style caches itself and auto-feeds cache index /
      position inputs, so a stateful model needs only its real inputs bound.
    - `plan_cache_budget_bytes` limits the memory kept for input shapes seen
      before (see `Model.load`).
    """

    def _load(ctx: Context, dev: DeviceLike = None) -> Model:
        return Model.load(
            ctx,
            source,
            device=dev,
            cache_capacity=cache_capacity,
            growable=growable,
            initial_cache_capacity=initial_cache_capacity,
            auto_positions=auto_positions,
            plan_cache_budget_bytes=plan_cache_budget_bytes,
        )

    is_gpu, dev_idx = _gpu_adapter_from_device(device)
    if not is_gpu:
        if thread_count is None and lanes == 1:
            return _load(get_default_context())
        ctx = Context(thread_count=thread_count, lanes=lanes)
        try:
            return _load(ctx)
        except Exception:
            ctx.close()
            raise

    if adapter_index is not None and dev_idx is not None and adapter_index != dev_idx:
        raise ValueError(
            f"conflicting GPU index: device={device!r} implies adapter {dev_idx}, "
            f"but adapter_index={adapter_index}"
        )
    resolved_adapter = adapter_index if adapter_index is not None else dev_idx

    ctx = Context.gpu(thread_count=thread_count, lanes=lanes, adapter_index=resolved_adapter, power=power, backend=backend)
    try:
        return _load(ctx, "gpu:0")
    except Exception:
        ctx.close()
        raise

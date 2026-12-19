# SPDX-License-Identifier: Apache-2.0
"""The wgpu-native runtime behind the optional GPU backend.

The native library never links wgpu-native; it opens the one the companion
``aion-wgpu`` package ships (``pip install aion-engine[gpu]``) through
``aion_gpu_load``, the first time a context asks for a GPU.

TODO: consider linking wgpu-native's static library (the prebuilt's
``lib/libwgpu_native.a`` / ``wgpu_native.lib``) into the extension and calling
``aion_gpu_use_linked`` instead; a C host can, unlike a Rust one, since that
library carries its own Rust std. GPU would then need no extra package and no
runtime loading, and ``aion-wgpu`` would retire. The cost: wgpu-native's code in
every install, CPU-only ones included, about 6-8 MB installed (2-3 MB of
download) per wheel.
"""
from __future__ import annotations

import importlib
import os

from .device import GpuAdapter
from .enums import AionGpuAdapterKind, AionGpuBackend, AionStatus
from .errors import AionError
from ._ffi._raw import ffi, lib
from ._ffi.status import raise_for_status

_INSTALL_HINT = "GPU support needs the wgpu-native runtime: install `aion-engine[gpu]`."


def ensure_gpu_runtime() -> None:
    """Open the ``aion-wgpu`` package's wgpu-native library (once per process)."""
    try:
        aion_wgpu = importlib.import_module("aion_wgpu")
    except ImportError:
        raise AionError(AionStatus.AION_UNSUPPORTED, _INSTALL_HINT) from None
    path = aion_wgpu.library_path()
    if path is None:
        raise AionError(
            AionStatus.AION_UNSUPPORTED,
            "The installed aion-wgpu package has no wgpu-native library; reinstall "
            "it (`uv sync --reinstall-package aion-wgpu` in a checkout).",
        )
    raise_for_status(lib.aion_gpu_load(os.fsencode(path)), what=f"aion_gpu_load({path})")


def gpu_adapters() -> list[GpuAdapter]:
    """The GPUs this machine offers; empty when it has none.

    Opens the GPU runtime first, like a context asking for a GPU does, so it
    raises `AionError` (`AION_UNSUPPORTED`) without `aion-engine[gpu]`.
    """
    ensure_gpu_runtime()
    count = ffi.new("size_t*")
    raise_for_status(lib.aion_gpu_adapters(ffi.NULL, 0, count), what="aion_gpu_adapters")
    n = int(count[0])
    if n == 0:
        return []
    infos = ffi.new("AionGpuAdapterInfo[]", n)
    raise_for_status(lib.aion_gpu_adapters(infos, n, count), what="aion_gpu_adapters")
    return [
        GpuAdapter(
            index=i,
            name=ffi.string(info.name).decode("utf-8", errors="replace"),
            vendor_id=int(info.vendor_id),
            backend=AionGpuBackend(int(info.backend)),
            kind=AionGpuAdapterKind(int(info.kind)),
            supported=bool(info.supported),
        )
        for i, info in enumerate(infos[0 : min(n, int(count[0]))])
    ]


__all__ = ["ensure_gpu_runtime", "gpu_adapters"]

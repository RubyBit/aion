# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
from types import TracebackType
from typing import TYPE_CHECKING, Any, Optional, cast

from .dtype import (
    dtype_name,
    is_quantized as _is_quant,
    numpy_dtype,
)
from .context import Context
from ._ffi.dlpack import dtype_kind, empty_view, export_capsule, host_view
from ._ffi.handles import TensorHandle
from ._ffi.runtime import (
    destroy_tensor,
    read_view,
    tensor_dtype,
    tensor_shape,
    tensor_to_dlpack,
)
from .enums import AionDType
from .types import NDArray

type TensorData = int | float | list[TensorData]

if TYPE_CHECKING:
    from typing_extensions import CapsuleType

_KDL_CPU = 1


class Tensor:
    """A model's output: host memory, owned by its Context, that no later run changes.

    `Session.output_tensor` hands one out. Data goes *in* as your own arrays, never
    as a `Tensor`: run inputs and state (`Session.run`, `Session.set_state`) and
    weights (`Builder.param`). A `Tensor` exports ``__dlpack__``, so it can be any
    of those too.

    It goes out, without copying, to any DLPack consumer: ``np.from_dlpack(t)`` /
    ``torch.from_dlpack(t)`` give a read-only view of its bytes. `numpy` and
    `tolist` copy.
    """

    # Instance attributes (assigned in `_from_handle`; declared here so type
    # checkers see them).
    _ctx_owner: "Context"
    _closed: bool
    _dtype_cache: Optional[AionDType]
    _shape_cache: Optional[tuple[int, ...]]
    _t: TensorHandle | None          # typed opaque native handle

    def __init__(self) -> None:
        raise TypeError(
            "a Tensor is a model output (Session.output_tensor); pass your own arrays "
            "to Session.run, Session.set_state and Builder.param instead"
        )

    @classmethod
    def _from_handle(cls, ctx: "Context", ptr: TensorHandle) -> "Tensor":
        self = cls.__new__(cls)
        self._ctx_owner = ctx
        self._t = ptr
        self._closed = False
        self._dtype_cache = None
        self._shape_cache = None
        ctx._register_child(self)
        return self

    @property
    def ptr(self) -> TensorHandle:
        return self._require_handle()

    def _require_handle(self) -> TensorHandle:
        if self._t is None:
            raise RuntimeError("Tensor has no concrete native handle")
        return self._t

    @property
    def ndim(self) -> int:
        return len(self.shape)

    # --- lifetime ----------------------------------------------------------

    def close(self) -> None:
        if self._closed:
            return
        handle = self._t
        # A context closes its children first; one closed after it (a finalizer at
        # interpreter exit) points into freed storage and must not call in.
        if handle is not None and not self._ctx_owner._closed:
            destroy_tensor(handle)
        try:
            self._ctx_owner._unregister_child(self)
        except Exception:
            pass
        self._t = None
        self._closed = True

    def __enter__(self) -> "Tensor":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover
        try:
            if not getattr(self, "_closed", True):
                self.close()
        except Exception:
            pass

    # --- metadata ----------------------------------------------------------

    def numel(self) -> int:
        return math.prod(self.shape)

    def __repr__(self) -> str:
        if getattr(self, "_closed", True):
            return "Tensor(<closed>)"
        try:
            return f"Tensor(shape={self.shape}, dtype={dtype_name(self.dtype)})"
        except Exception:
            return "Tensor(<uninitialized>)"

    @property
    def dtype(self) -> AionDType:
        if self._dtype_cache is None:
            self._dtype_cache = tensor_dtype(self._require_handle())
        return self._dtype_cache

    @property
    def shape(self) -> tuple[int, ...]:
        if self._shape_cache is None:
            self._shape_cache = tensor_shape(self._require_handle())
        return self._shape_cache

    # --- host reads -----------------------------------------------------------

    def _flat_values(self) -> list[int | float]:
        if _is_quant(self.dtype):
            raise NotImplementedError(
                f"{dtype_name(self.dtype)}: quantized tensors cannot be converted to Python values"
            )
        buf, view = empty_view(self.shape, dtype_kind(self.dtype))
        read_view(self._require_handle(), view)
        return list(buf[0 : self.numel()])

    def tolist(self) -> TensorData:
        """Return the tensor as nested Python lists."""
        values = self._flat_values()

        def build(shape: tuple[int, ...], offset: int = 0) -> tuple[object, int]:
            if not shape:
                return values[offset], offset + 1
            items: list[object] = []
            for _ in range(shape[0]):
                item, offset = build(shape[1:], offset)
                items.append(item)
            return items, offset

        result, _ = build(self.shape)
        return cast(TensorData, result)

    def item(self) -> int | float:
        """Return the value of a one-element tensor as a Python scalar."""
        if self.numel() != 1:
            raise ValueError(f"item() requires one element, got {self.numel()}")
        return self._flat_values()[0]

    def numpy(self) -> NDArray:
        """A copy of the tensor as a new numpy array (scalar dtypes only).

        For a view of the tensor's bytes without the copy, use
        ``np.from_dlpack(tensor)`` (read-only).
        """
        try:
            import numpy as np
        except ImportError as e:  # pragma: no cover
            raise ImportError("NumPy is required; install aion-engine[numpy]") from e
        if _is_quant(self.dtype):
            raise NotImplementedError(f"{dtype_name(self.dtype)}: quantized tensors have no numpy representation")
        out = np.empty(self.shape, dtype=numpy_dtype(self.dtype))
        read_view(self._require_handle(), host_view(out))
        return out

    # --- DLPack export -------------------------------------------------------

    def __dlpack__(
        self,
        *,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> CapsuleType:
        """Export the tensor's bytes to a DLPack consumer, without copying.

        The export is read-only and stays valid after the tensor is closed. Scalar
        dtypes only; ``copy=True`` exports a private, writable copy (numpy's).
        """
        if stream is not None:
            raise BufferError("an Aion host tensor takes no stream")
        if max_version is None or max_version[0] < 1:
            raise BufferError("Aion exports DLPack 1.x (versioned) capsules only")
        if dl_device is not None and tuple(dl_device) != (_KDL_CPU, 0):
            raise BufferError(f"cannot export to device {dl_device}: an Aion tensor is host memory")
        if copy:
            return cast("CapsuleType", self.numpy().__dlpack__(max_version=max_version))
        return export_capsule(tensor_to_dlpack(self._require_handle()))

    def __dlpack_device__(self) -> tuple[int, int]:
        return (_KDL_CPU, 0)


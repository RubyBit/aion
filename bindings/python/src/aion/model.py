# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Buffer
from dataclasses import dataclass
from types import TracebackType
from typing import TYPE_CHECKING, Iterable, Mapping, TypeAlias, Union

from .device import DeviceLike, _is_cpu, _normalize_device
from ._ffi.dlpack import HostView, host_view
from ._ffi.handles import ModelHandle, SessionHandle
from ._ffi.runtime import (
    create_session,
    destroy_model,
    destroy_session,
    load_model,
    model_count,
    model_dtype,
    model_name,
    model_output_is_state,
    model_shape,
    reset_session_state,
    run_session,
    session_output_tensor,
    session_position,
    set_session_position,
    set_session_state,
    set_state_input_policy,
)
from .enums import AionDType
from .types import ArrayLike, NDArray

if TYPE_CHECKING:
    from .context import Context
    from .tensor import Tensor

# What a run or set_state takes: a numpy array or any other ``__dlpack__``
# exporter (an aion Tensor too), or nested sequences of numbers.
InputValue: TypeAlias = Union["Tensor", ArrayLike]


@dataclass(frozen=True)
class TensorSpec:
    """An input or output. A free axis of `shape` is a string: a name whose size each run's
    inputs give, or for an output a formula over those names, as in ``(1, "(T + 1) // 2")``."""

    name: str
    dtype: AionDType
    shape: tuple[int | str, ...]


class Model:
    """A model's weights and compiled programs, shared by its sessions.

    A model runs nothing itself: `session()` opens one request against it, with
    its own recurrent state and position. Every session of a model
    shares its weights and compiled programs, so a second one costs its state,
    not another copy of the model. Sessions keep their model alive, so closing a
    model with sessions still open frees it only once they close too.
    """

    def __init__(self, ctx: "Context", ptr: ModelHandle) -> None:
        # Strong ref: a model must keep its Context alive.
        self._ctx_owner = ctx
        self._ctx_owner._register_child(self)
        self._m: ModelHandle | None = ptr
        self._closed = False
        # A model produced by tracing/Builder.compile shares (does not copy) the
        # builder's weight tensors, so the builder must outlive the model. When
        # set, it is closed together with the model.
        self._authoring_builder = None
        self._input_dtype_map: dict[str, AionDType] | None = None
        self._default_outputs: list[str] | None = None

    def _attach_authoring_builder(self, builder: object) -> None:
        # A traced/compiled model shares the builder's weight tensor *handles*, but
        # the underlying storage is Context-owned and freed only at context
        # destroy, so child teardown order is safe. The builder stays a context
        # child (torn down in the context's controlled sequence like any other);
        # this strong ref lets an explicit model.close() also close it promptly.
        self._authoring_builder = builder

    @property
    def ptr(self) -> ModelHandle:
        return self._require_handle()

    def _require_handle(self) -> ModelHandle:
        if self._m is None:
            raise RuntimeError("Model is closed")
        return self._m

    @property
    def context(self) -> "Context":
        """Owning context for this model."""

        return self._ctx_owner

    def close(self) -> None:
        if self._closed:
            return
        handle = self._m
        # A context closes its children first; one closed after it (a finalizer at
        # interpreter exit) points into freed storage and must not call in.
        if handle is not None and not self._ctx_owner._closed:
            destroy_model(handle)
        try:
            self._ctx_owner._unregister_child(self)
        except Exception:
            pass
        self._m = None
        self._closed = True
        # Drop the strong ref to the traced builder. Do NOT close it here: it is a
        # context child torn down in the context's controlled sequence, and closing
        # it mid-teardown races the context finalizer. Dropping the ref lets it be
        # collected once nothing else references it.
        self._authoring_builder = None

    def __enter__(self) -> "Model":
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

    @classmethod
    def load(
        cls,
        ctx: "Context",
        source: str | Buffer,
        *,
        device: DeviceLike = None,
        cache_capacity: int | None = None,
        growable: bool = False,
        initial_cache_capacity: int = 8,
        auto_positions: bool = True,
        plan_cache_budget_bytes: int | None = None,
    ) -> "Model":
        """Load a model onto `device` (default CPU).

        `source` is the path of an ``.aion`` file, or a buffer that holds one (bytes, a
        memory map). A buffer aligned to 64 bytes is used in place, and must not change
        while the model lives; any other is copied, as ``bytes`` always are. Prefer the
        path for a model that is a file: it takes less memory.

        The GPU it targets must be registered on `ctx` (see `Context(gpus=...)`
        or `Context.gpu()`). The model's backend and weight layout follow the
        device; inputs stay host tensors, uploaded for each run, and outputs are
        read back when fetched.

        Role-declared state (models converted with input roles), applied to
        every session:
        - `cache_capacity`: capacity in tokens for every sequence-cache input
          whose capacity axis is a free dim symbol; the runtime allocates and
          zeroes those caches itself (nothing to set).
        - `growable=True`: start those caches at `initial_cache_capacity` tokens
          and grow them on demand up to `cache_capacity`.
        - `auto_positions`: feed role-declared `cache_write_index` /
          `cache_visible_end` / `positions` inputs from the session's tracked
          position (advanced per run by the tokens input's sequence length).
          Binding one of those inputs manually always overrides its auto value.

        `plan_cache_budget_bytes`: the most memory kept by programs compiled for
        input shapes seen before, least recently used dropped first (default 64 MiB).
        A dropped shape is compiled again when it comes back.
        """

        device_kind: int | None = None
        device_index = 0
        if device is not None and not _is_cpu(device):
            device_kind, device_index = _normalize_device(device)

        handle = load_model(
            ctx.ptr,
            source,
            device_kind=device_kind,
            device_index=device_index,
            cache_capacity=cache_capacity,
            growable=growable,
            initial_cache_capacity=initial_cache_capacity,
            auto_positions=auto_positions,
            plan_cache_budget_bytes=plan_cache_budget_bytes,
        )
        return cls(ctx, handle)

    def session(self) -> "Session":
        """Open a session: one sequence's inputs, state and position."""
        handle = create_session(self._require_handle())
        return Session(self, handle)

    def input_count(self) -> int:
        return model_count(self._require_handle(), "input")

    def output_count(self) -> int:
        return model_count(self._require_handle(), "output")

    def input_names(self) -> list[str]:
        n = self.input_count()
        return [model_name(self._require_handle(), "input", i) for i in range(n)]

    def output_names(self) -> list[str]:
        n = self.output_count()
        return [model_name(self._require_handle(), "output", i) for i in range(n)]

    def input_specs(self) -> list[TensorSpec]:
        names = self.input_names()
        return [TensorSpec(name=name, dtype=self.input_dtype(i), shape=self.input_shape(i)) for i, name in enumerate(names)]

    def output_specs(self) -> list[TensorSpec]:
        names = self.output_names()
        return [TensorSpec(name=name, dtype=self.output_dtype(i), shape=self.output_shape(i)) for i, name in enumerate(names)]

    def input_dtype(self, index: int) -> AionDType:
        return model_dtype(self._require_handle(), "input", index)

    def input_shape(self, index: int) -> tuple[int | str, ...]:
        return model_shape(self._require_handle(), "input", index)

    def output_dtype(self, index: int) -> AionDType:
        return model_dtype(self._require_handle(), "output", index)

    def output_shape(self, index: int) -> tuple[int | str, ...]:
        return model_shape(self._require_handle(), "output", index)

    def output_is_state(self, index: int) -> bool:
        """Whether output `index` is io-aliased recurrent state (a `next_*` carry
        the runtime already writes back into its input slot every run)."""
        return model_output_is_state(self._require_handle(), index)

    def _input_dtypes(self) -> dict[str, AionDType]:
        """Each input's declared dtype by name; a model's signature never changes."""
        if self._input_dtype_map is None:
            self._input_dtype_map = {spec.name: spec.dtype for spec in self.input_specs()}
        return self._input_dtype_map

    def _default_output_names(self) -> list[str]:
        """All outputs except io-aliased state carries (KV caches etc.), which the
        runtime already persists: copying them out per run is pure overhead.
        All outputs when every output is a state carry."""
        if self._default_outputs is None:
            names = self.output_names()
            non_state = [n for i, n in enumerate(names) if not self.output_is_state(i)]
            self._default_outputs = non_state if non_state else names
        return self._default_outputs


class Session:
    """One request against a `Model`: its recurrent state (KV caches, a
    stream's carry), position and last outputs. A run is given its inputs.

    Open one per concurrent sequence with `Model.session()`.
    """

    def __init__(self, model: Model, ptr: SessionHandle) -> None:
        self._model = model
        self._ctx_owner = model._ctx_owner
        # The model's signature, read now: a session outlives a closed `Model`
        # (the core keeps the model alive for it) and never reads its handle.
        self._input_dtypes = model._input_dtypes()
        self._default_outputs = model._default_output_names()
        self._ctx_owner._register_child(self)
        self._s: SessionHandle | None = ptr
        self._closed = False

    @property
    def model(self) -> Model:
        return self._model

    @property
    def ptr(self) -> SessionHandle:
        return self._require_handle()

    def _require_handle(self) -> SessionHandle:
        if self._s is None:
            raise RuntimeError("Session is closed")
        return self._s

    def close(self) -> None:
        if self._closed:
            return
        handle = self._s
        if handle is not None and not self._ctx_owner._closed:
            destroy_session(handle)
        try:
            self._ctx_owner._unregister_child(self)
        except Exception:
            pass
        self._s = None
        self._closed = True

    def __enter__(self) -> "Session":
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

    def _view(self, name: str, value: InputValue) -> HostView:
        if not isinstance(name, str):
            raise TypeError("input names must be str")
        # Host data is read as the input's declared dtype (float64 arrays as
        # float32, int64 token ids as int32, ...) by the core, in one pass.
        return host_view(value, self._input_dtypes.get(name))

    def set_state(self, name: str, value: InputValue) -> None:
        """Set the value recurrent-state input `name` starts the next run from,
        copied in: a KV cache restored or taken from another session's state
        output, a stream's first carry. Its shape sets the state's size; later
        runs carry the state on from there. ``reset_state`` drops it if no run
        has started from it yet."""
        set_session_state(self._require_handle(), name, self._view(name, value))

    def set_state_input_growable(
        self,
        name: str,
        *,
        initial_capacity: int,
        max_capacity: int,
        growth_numerator: int = 2,
        growth_denominator: int = 1,
    ) -> None:
        """Make an io-aliased recurrent-state input grow on demand.

        The state slot starts at `initial_capacity` tokens and the runtime grows
        it (device-resident growth included) up to `max_capacity` as writes cross
        the current size, so callers need not pre-allocate the maximum. `growth_*`
        is the geometric factor (default 2x).
        """
        if not isinstance(name, str):
            raise TypeError("name must be a str")
        set_state_input_policy(
            self._require_handle(),
            name,
            kind="growable",
            initial_capacity=initial_capacity,
            max_capacity=max_capacity,
            growth_numerator=growth_numerator,
            growth_denominator=growth_denominator,
        )

    def set_state_input_rolling(self, name: str, *, retained_history: int) -> None:
        """Retain bounded history while allowing physical append headroom."""
        if not isinstance(name, str):
            raise TypeError("name must be a str")
        set_state_input_policy(
            self._require_handle(),
            name,
            kind="rolling",
            retained_history=retained_history,
        )

    @property
    def position(self) -> int:
        """Tokens consumed so far by position auto-management (0 when disabled)."""
        return session_position(self._require_handle())

    def set_position(self, tokens: int) -> None:
        """Overwrite the auto-tracked position (restore / rollback)."""
        set_session_position(self._require_handle(), tokens)

    def run(
        self,
        inputs: Mapping[str, InputValue] | None = None,
        *,
        outputs: Iterable[str] | None = None,
    ) -> dict[str, NDArray]:
        """Run the model on `inputs` and return outputs as NumPy arrays.

        The run reads each input only during the call: in place when it already
        is what the input stores (its dtype, row-major), otherwise converted. An
        input not given is zeros; position controls follow ``position``;
        recurrent state is carried by the session (see ``set_state``) and is
        never given here.

        Returns the non-state outputs by default (io-aliased carries such as
        ``next_k_cache.*`` stay inside the session); ``outputs=[...]`` names
        which to return, ``outputs=()`` none. ``output_tensor`` fetches one
        without copying it into NumPy.
        """
        given = [(name, self._view(name, value)) for name, value in (inputs or {}).items()]
        run_session(self._require_handle(), given)
        out_names = list(outputs) if outputs is not None else self._default_outputs
        outs: dict[str, NDArray] = {}
        for name in out_names:
            t = self.output_tensor(name)
            try:
                outs[name] = t.numpy()
            finally:
                t.close()
        return outs

    def reset_state(self) -> None:
        """Zero all recurrent (io-aliased) input state (KV caches, LSTM h/c, ...)
        and rewind the position.

        Call this between independent sequences (e.g. utterances) instead of
        opening a new session. No-op before the first ``run()``.
        """
        reset_session_state(self._require_handle())

    def output_tensor(self, name: str) -> "Tensor":
        """The most recent run's output ``name``, as a snapshot you own.

        Later runs never change it, so fetch again after each ``run()`` for the
        new value, and ``close()`` a handle you are done with.
        """
        if not isinstance(name, str):
            raise TypeError("name must be a str")
        from .tensor import Tensor

        handle = session_output_tensor(self._require_handle(), name)
        return Tensor._from_handle(self._ctx_owner, handle)

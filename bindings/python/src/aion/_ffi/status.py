# SPDX-License-Identifier: Apache-2.0
"""Translate native status codes into the public Python exception."""
from __future__ import annotations

from ..enums import AionStatus
from ..errors import AionError, Diagnostic
from ._raw import ffi, lib


def _status_string(status: int) -> str:
    try:
        value = lib.aion_status_string(status)
    except Exception:
        return f"AionStatus({status})"
    if value == ffi.NULL:
        return f"AionStatus({status})"
    return ffi.string(value).decode("utf-8", errors="replace")


def _last_error_message() -> str:
    out_len = ffi.new("size_t*")
    lib.aion_last_error_message(ffi.NULL, 0, out_len)
    size = int(out_len[0])
    if size <= 0:
        return ""
    buf = ffi.new("char[]", size + 1)
    lib.aion_last_error_message(buf, size + 1, out_len)
    return ffi.string(buf).decode("utf-8", errors="replace")


def raise_for_status(status: int) -> None:
    """Raise the calling thread's last error when `status` is not OK. Every
    failing call leaves a message naming itself, and some a diagnostic."""
    typed_status = AionStatus(int(status))
    if typed_status == AionStatus.AION_OK:
        return
    message = _last_error_message() or _status_string(int(status))
    diagnostic = None
    detail = ffi.new("AionDiagnostic*")
    lib.aion_last_diagnostic(detail)
    if detail.phase:
        diagnostic = Diagnostic(
            phase={1: "validation", 2: "lowering", 3: "execution"}.get(int(detail.phase), "unknown"),
            output_value=int(detail.output_value),
            code=bytes(ffi.buffer(detail.code, detail.code_len)).decode("utf-8"),
            operation=bytes(ffi.buffer(detail.operation, detail.operation_len)).decode("utf-8"),
        )
    raise AionError(typed_status, message, diagnostic)


__all__ = ["raise_for_status"]

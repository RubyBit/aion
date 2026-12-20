// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

use aion_engine_sys as sys;
use std::fmt;

/// What kind of failure an [`Error`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Status {
    /// A wrong argument: an unknown name, a shape or dtype that does not fit.
    InvalidArgument,
    OutOfMemory,
    /// Not supported by this build, this device or this tensor.
    Unsupported,
    /// A failure inside aion.
    Internal,
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Status::InvalidArgument => "invalid argument",
            Status::OutOfMemory => "out of memory",
            Status::Unsupported => "unsupported",
            Status::Internal => "internal error",
        })
    }
}

/// Where in aion a failure happened.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Phase {
    /// Checking the model or its inputs.
    Validation,
    /// Compiling a program for the inputs' shapes.
    Lowering,
    /// Running it.
    Execution,
}

/// Structured detail aion gives for some failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Diagnostic {
    pub phase: Phase,
    /// The graph value the failure concerns.
    pub output_value: u32,
    /// A stable identifier of the failure, for matching on.
    pub code: &'static str,
    /// The operation that failed.
    pub operation: &'static str,
}

/// An error from aion, or from checks this crate makes before calling it.
/// The message names the call that failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
#[non_exhaustive]
pub struct Error {
    pub status: Status,
    pub message: String,
    pub diagnostic: Option<Diagnostic>,
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

impl Error {
    pub(crate) fn new(status: Status, call: &str, what: impl fmt::Display) -> Error {
        Error { status, message: format!("{call}: {what}"), diagnostic: None }
    }

    pub(crate) fn invalid(call: &str, what: impl fmt::Display) -> Error {
        Error::new(Status::InvalidArgument, call, what)
    }
}

fn status_of(status: sys::AionStatus) -> Option<Status> {
    match status {
        sys::AionStatus::AION_OK => None,
        sys::AionStatus::AION_INVALID_ARGUMENT => Some(Status::InvalidArgument),
        sys::AionStatus::AION_OUT_OF_MEMORY => Some(Status::OutOfMemory),
        sys::AionStatus::AION_UNSUPPORTED => Some(Status::Unsupported),
        _ => Some(Status::Internal),
    }
}

/// Ok, or the calling thread's last error: every failing aion call leaves a
/// message naming itself, and some a diagnostic. Called right after the call,
/// on the same thread.
pub(crate) fn check(status: sys::AionStatus) -> Result<()> {
    let Some(s) = status_of(status) else { return Ok(()) };
    let mut buf = [0u8; 1024];
    let mut len = 0usize;
    // SAFETY: the buffer is `buf.len()` bytes.
    unsafe { sys::aion_last_error_message(buf.as_mut_ptr().cast(), buf.len(), &mut len) };
    let text = &buf[..len.min(buf.len() - 1)];
    let message = if text.is_empty() { s.to_string() } else { String::from_utf8_lossy(text).into_owned() };
    Err(Error { status: s, message, diagnostic: diagnostic() })
}

fn diagnostic() -> Option<Diagnostic> {
    let mut d = sys::AionDiagnostic {
        phase: 0,
        output_value: 0,
        code: std::ptr::null(),
        code_len: 0,
        operation: std::ptr::null(),
        operation_len: 0,
    };
    // SAFETY: `d` is a valid out-parameter.
    if unsafe { sys::aion_last_diagnostic(&mut d) } != sys::AionStatus::AION_OK {
        return None;
    }
    let phase = match d.phase {
        1 => Phase::Validation,
        2 => Phase::Lowering,
        3 => Phase::Execution,
        _ => return None,
    };
    Some(Diagnostic {
        phase,
        output_value: d.output_value,
        // SAFETY: aion's diagnostic strings are static and live for the process.
        code: unsafe { static_str(d.code, d.code_len) },
        operation: unsafe { static_str(d.operation, d.operation_len) },
    })
}

unsafe fn static_str(ptr: *const std::ffi::c_char, len: usize) -> &'static str {
    if ptr.is_null() || len == 0 {
        return "";
    }
    // SAFETY: the caller guarantees `len` bytes at `ptr` that live for the process.
    let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) };
    std::str::from_utf8(bytes).unwrap_or("")
}

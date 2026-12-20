// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

use crate::error::{Error, Result, Status, check};
use crate::input::Input;
use crate::model::{Growable, Model};
use crate::tensor::Tensor;
use aion_engine_sys as sys;
use std::ffi::CString;
use std::ptr::NonNull;

/// How a session sizes one of its recurrent-state inputs (a KV cache), instead
/// of the caller setting one at the largest size it could need.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StatePolicy {
    /// The size it is set or created at.
    Fixed,
    /// Starts small and grows as the sequence does.
    Growable(Growable),
    /// Keeps the last `retained_history_tokens` positions the model needs and
    /// lets older ones go.
    Rolling { retained_history_tokens: u64 },
}

/// One request against a [`Model`]: its recurrent state (KV caches, a stream's
/// carry), its position, and its last outputs.
///
/// Sessions of one model share its weights and compiled programs, and run in
/// parallel on different threads. One session runs one thing at a time: it can
/// move between threads (`Send`) but not be shared by them (not `Sync`).
///
/// ```compile_fail
/// fn shared<T: Sync>() {}
/// shared::<aion_engine::Session>();
/// ```
///
/// A run's inputs are borrowed for the call, so they cannot change while it
/// reads them:
///
/// ```compile_fail
/// # fn f(mut s: aion_engine::Session) -> aion_engine::Result<()> {
/// let mut x = vec![0.0f32; 4];
/// let input = aion_engine::Input::new(&[1, 4], &x)?;
/// x[0] = 1.0;
/// s.run(&[("x", input)])?;
/// # Ok(())
/// # }
/// ```
pub struct Session {
    ptr: NonNull<sys::AionSession>,
    model: Model,
}

// SAFETY: aion lets a session be used from one thread at a time, whichever.
unsafe impl Send for Session {}

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: owned.
        unsafe { sys::aion_session_destroy(self.ptr.as_ptr()) }
    }
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session").field("position", &self.position()).finish_non_exhaustive()
    }
}

impl Session {
    pub(crate) fn new(model: Model, ptr: *mut sys::AionSession) -> Result<Session> {
        let ptr = NonNull::new(ptr).ok_or_else(|| Error::new(Status::Internal, "session", "no session returned"))?;
        Ok(Session { ptr, model })
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Run the model on `inputs`, read only during the call. An input not given
    /// is zeros; position controls not given follow [`position`](Session::position),
    /// which the run advances when the model tracks one. Recurrent state is never
    /// given here: the session carries it (see [`set_state`](Session::set_state)).
    pub fn run(&mut self, inputs: &[(&str, Input<'_>)]) -> Result<()> {
        // All names NUL-terminated in one buffer: one allocation, not one each.
        let mut names = Vec::with_capacity(inputs.iter().map(|(n, _)| n.len() + 1).sum());
        for (name, _) in inputs {
            if name.as_bytes().contains(&0) {
                return Err(Error::invalid("run", format!("{name:?} holds a NUL byte")));
            }
            names.extend_from_slice(name.as_bytes());
            names.push(0);
        }
        let mut offset = 0;
        let given: Vec<sys::AionInput> = inputs
            .iter()
            .map(|(name, input)| {
                // SAFETY: `offset` is the start of this name in `names`.
                let ptr = unsafe { names.as_ptr().add(offset) }.cast();
                offset += name.len() + 1;
                sys::AionInput { name: ptr, view: input.dl() }
            })
            .collect();
        // SAFETY: a live session used by this thread alone; `given` points into
        // `names` and `inputs`, which outlive the call, and aion only reads them.
        let status = unsafe { sys::aion_session_run(self.ptr.as_ptr(), given.as_ptr(), given.len()) };
        check(status)
    }

    /// Set the value recurrent-state input `name` starts the next run from,
    /// copied in: a KV cache restored or taken from another session's state
    /// output, a stream's first carry. Its shape sets the state's size; later
    /// runs carry the state on from there.
    pub fn set_state(&mut self, name: &str, value: Input<'_>) -> Result<()> {
        let c_name = c_name("set_state", name)?;
        let view = value.dl();
        // SAFETY: a live session; `view` describes `value`, read during the call.
        let status = unsafe { sys::aion_session_set_state(self.ptr.as_ptr(), c_name.as_ptr(), &view) };
        check(status)
    }

    /// The last run's output `name`, as a tensor of its own: later runs leave it
    /// unchanged.
    pub fn output(&self, name: &str) -> Result<Tensor> {
        const CALL: &str = "output";
        let c_name = c_name(CALL, name)?;
        let mut out = std::ptr::null_mut();
        // SAFETY: a live session; `out` a valid out-parameter.
        let status = unsafe { sys::aion_session_output_tensor(self.ptr.as_ptr(), c_name.as_ptr(), &mut out) };
        check(status)?;
        Tensor::from_raw(self.model.context().clone(), out, CALL)
    }

    /// Zero the recurrent state (KV caches, carries), drop a value set and not
    /// yet run from, and rewind the position, for the next independent sequence.
    pub fn reset_state(&mut self) -> Result<()> {
        // SAFETY: a live session.
        let status = unsafe { sys::aion_session_reset_state(self.ptr.as_ptr()) };
        check(status)
    }

    /// Tokens consumed so far, when the model tracks positions (0 otherwise).
    pub fn position(&self) -> u64 {
        let mut tokens = 0;
        // SAFETY: a live session; `tokens` a valid out-parameter. Fails only on
        // null arguments.
        unsafe { sys::aion_session_position(self.ptr.as_ptr(), &mut tokens) };
        tokens
    }

    /// Move the tracked position, to restore a session or roll it back.
    pub fn set_position(&mut self, tokens: u64) {
        // SAFETY: a live session. Fails only on a null session.
        unsafe { sys::aion_session_set_position(self.ptr.as_ptr(), tokens) };
    }

    /// Size recurrent-state input `name` by `policy` instead of at its set
    /// size.
    pub fn set_state_policy(&mut self, name: &str, policy: StatePolicy) -> Result<()> {
        const CALL: &str = "set_state_policy";
        let c_name = c_name(CALL, name)?;
        let (kind, g, retained) = match policy {
            StatePolicy::Fixed => (0, None, 0),
            StatePolicy::Growable(g) => (1, Some(g), 0),
            StatePolicy::Rolling { retained_history_tokens } => (2, None, retained_history_tokens),
        };
        let g = g.unwrap_or(Growable { initial_tokens: 0, max_tokens: 0, growth_numerator: 0, growth_denominator: 0 });
        // SAFETY: a live session and a NUL-terminated name.
        let status = unsafe {
            sys::aion_session_set_state_input_policy(
                self.ptr.as_ptr(),
                c_name.as_ptr(),
                kind,
                g.initial_tokens,
                g.growth_numerator,
                g.growth_denominator,
                g.max_tokens,
                retained,
            )
        };
        check(status)
    }
}

fn c_name(call: &str, name: &str) -> Result<CString> {
    CString::new(name).map_err(|_| Error::invalid(call, format!("{name:?} holds a NUL byte")))
}

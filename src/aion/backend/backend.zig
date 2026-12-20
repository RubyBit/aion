// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");
const types = @import("types.zig");
const executable = @import("../runtime/executable.zig");
const tensor_store = @import("../runtime/tensor_store.zig");

// Local aliases (NOT re-exports). Use `types.zig` / `utils.zig` directly from other files.
const BackendKind = types.BackendKind;
const BackendCaps = types.BackendCaps;
const BackendError = types.BackendError;
const Layout = types.Layout;
const BufferViewConst = types.BufferViewConst;
const BufferViewMut = types.BufferViewMut;
const ElemwiseBinaryOp = types.ElemwiseBinaryOp;
const ReduceOp = types.ReduceOp;
const MatMulParams = types.MatMulParams;

pub const ExecuteProgramError = BackendError || tensor_store.StoreError;

/// One plan instance's execution state: what a backend keeps between runs of one
/// program in one frame (on a GPU, the bind groups and uniforms recorded for that
/// frame's buffers, and its scratch). One run uses it at a time; runs on
/// different `Run`s may execute concurrently on different threads.
pub const Run = struct {
    ctx: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        /// Execute a validated program against `store`.
        ///
        /// Contract:
        /// - `prog` has been validated end-to-end by the compiler (Graph -> ExecutableProgram).
        /// - Implementation must not perform per-op argument checking; only backend/storage errors can occur.
        execute: *const fn (ctx: *anyopaque, prog: *const executable.ExecutableProgram, store: tensor_store.TensorStore) ExecuteProgramError!void,
        /// Wait for this run's submitted work and drop what it holds that may
        /// retain tensor backings. Called before its frame is freed.
        retireResources: *const fn (ctx: *anyopaque) void,
        deinit: *const fn (ctx: *anyopaque) void,
    };

    pub fn execute(self: Run, prog: *const executable.ExecutableProgram, store: tensor_store.TensorStore) ExecuteProgramError!void {
        return self.vtable.execute(self.ctx, prog, store);
    }

    pub fn retireResources(self: Run) void {
        self.vtable.retireResources(self.ctx);
    }

    pub fn deinit(self: Run) void {
        self.vtable.deinit(self.ctx);
    }
};

/// A backend's state for one model: caches keyed by the model's weights (packed
/// convolution weights, say), shared by every run of the model's programs and
/// safe to use from concurrent runs.
///
/// `createRun` gives each plan instance its own execution state. `execute` runs
/// through a `Run` the session keeps for itself, for single-threaded callers
/// (tests, benches): it must not overlap another `execute` on the same session.
pub const Session = struct {
    ctx: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        createRun: *const fn (ctx: *anyopaque) tensor_store.StoreError!Run,
        /// The session's own run (see `execute`).
        ownRun: *const fn (ctx: *anyopaque) Run,
        /// Release backend-local session bookkeeping. Every `Run` made from it
        /// must be gone.
        deinit: *const fn (ctx: *anyopaque) void,
    };

    pub fn createRun(self: Session) tensor_store.StoreError!Run {
        return self.vtable.createRun(self.ctx);
    }

    pub fn execute(self: Session, prog: *const executable.ExecutableProgram, store: tensor_store.TensorStore) ExecuteProgramError!void {
        return self.vtable.ownRun(self.ctx).execute(prog, store);
    }

    /// Wait for the session's own run's work and drop what it retains.
    pub fn retireResources(self: Session) void {
        self.vtable.ownRun(self.ctx).retireResources();
    }

    pub fn deinit(self: Session) void {
        self.vtable.deinit(self.ctx);
    }
};

pub const Backend = struct {
    ctx: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        kind: *const fn (ctx: *anyopaque) BackendKind,
        name: *const fn (ctx: *anyopaque) []const u8,
        caps: *const fn (ctx: *anyopaque) BackendCaps,
        deinit: *const fn (ctx: *anyopaque) void,

        /// Build a `Session`, released via `Session.deinit`. The backend's
        /// device-global caches are shared and safe under concurrent runs, so
        /// several live sessions over one backend are fine. Creation only
        /// allocates host bookkeeping, so it faults with `StoreError` (OOM), not
        /// the full execution error set.
        createSession: *const fn (ctx: *anyopaque) tensor_store.StoreError!Session,
    };

    pub fn kind(self: Backend) BackendKind {
        return self.vtable.kind(self.ctx);
    }

    pub fn name(self: Backend) []const u8 {
        return self.vtable.name(self.ctx);
    }

    pub fn caps(self: Backend) BackendCaps {
        return self.vtable.caps(self.ctx);
    }

    pub fn deinit(self: Backend) void {
        self.vtable.deinit(self.ctx);
    }

    pub fn createSession(self: Backend) tensor_store.StoreError!Session {
        return self.vtable.createSession(self.ctx);
    }

    /// Convenience one-shot execution: build an ephemeral session, run `prog`,
    /// tear it down. Correct, but its caches die with it: callers that execute
    /// repeatedly (production, benches) hold a `Session`.
    pub fn executeProgram(
        self: Backend,
        prog: *const executable.ExecutableProgram,
        store: tensor_store.TensorStore,
    ) ExecuteProgramError!void {
        var session = try self.createSession();
        defer session.deinit();
        return session.execute(prog, store);
    }
};

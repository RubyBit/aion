// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! One request against a model: the recurrent state it carries from run to run
//! (KV caches, a stream's carry), its position, and its last outputs. A run is
//! given its inputs, and holds them only while it runs.
//! Weights and compiled programs belong to the model and are shared by all of its
//! sessions.
//!
//! A session's store holds its tensors at fixed ids, the same in every session of
//! the model: input `i` at `Model.inputSlot(i)`, output `j` at `Model.outputSlot(j)`.
//! A program binds those ids, so it runs for any session; a run points the
//! program's frame (its activations) at this session's store, executes, and moves
//! the outputs out of the frame into the session.
//!
//! - An input slot borrows the bytes of what feeds it for the length of a run (what
//!   the run was given, or a tensor the session made: zeros for an input it was not
//!   given, the position controls), or receives a copy of them when the program
//!   reads it on the device or writes it.
//! - A state input's slot owns its bytes and carries them across runs; the output
//!   aliased to it is moved back into it after each run.
//! - An output slot receives the output's bytes from the frame by move when it can,
//!   so a steady-state run copies nothing.
//!
//! One thread uses a session at a time. Sessions of one context may run on
//! different threads at once: the context's lock (held by the C ABI around every
//! call) serializes the bookkeeping, and `runUnlocking` lets go of it while the
//! program executes and `outputTensorUnlocking` while it waits on the device.

const std = @import("std");

const package_file = @import("../storage/aion_file.zig");
const manager_mod = @import("../storage/manager.zig");
const api_errors = @import("errors.zig");
const diagnostic = @import("../diagnostic.zig");

const model_mod = @import("model.zig");
const types_mod = @import("model/types.zig");
const signatures = @import("model/signatures.zig");
const sequence_cache = @import("model/sequence_cache.zig");

const host_view = @import("host_view.zig");
const HostView = host_view.HostView;

const Model = model_mod.Model;
const Instance = model_mod.Instance;
const Tensor = types_mod.Tensor;
const StorageManager = types_mod.StorageManager;
const TensorId = types_mod.TensorId;
const DType = types_mod.DType;
const SequenceCachePolicy = types_mod.SequenceCachePolicy;

const none = types_mod.invalid_tensor_id;
const scalar_shape = [_]usize{1};

/// What feeds an input: a tensor of the model's context, or a view of the
/// caller's host memory. A run reads a view in place when it already is what the
/// input stores (its dtype, row-major, aligned) and otherwise converts it in one
/// copy; either way only during the call.
pub const Value = union(enum) {
    tensor: Tensor,
    view: HostView,
};

/// One input a run is given, by name.
pub const Input = struct {
    name: []const u8,
    value: Value,
};

pub const Session = struct {
    allocator: std.mem.Allocator,
    model: *Model,
    store: *StorageManager,
    /// Per input: what the run under way was given for it (null outside a run, and
    /// for an input it was not given).
    given: []?Tensor,
    /// Per input: the session's tensor a host view goes through: it lends the
    /// view's bytes for the run, or holds them converted (`none` until needed).
    staged: []TensorId,
    /// Per input: a tensor the session made to feed it when a run is not given
    /// one (`none` until needed). For a state input it is the seed its slot starts
    /// from: it gives the state its shape, and has bytes only from `setState` until
    /// the slot has taken them. Otherwise zeros, or position controls when `fed`.
    values: []TensorId,
    /// Whether `values[i]` holds position controls written this run.
    fed: []bool,
    /// Whether `values[i]` holds zeros.
    values_zero: []bool,
    /// Per state input: whether its slot has been sized and seeded.
    slot_ready: []bool,
    /// Per state input: bumped when a new seed is set, and the version the slot was
    /// last seeded from. They differ while a seed is owed.
    bind_versions: []u64,
    synced_versions: []u64,
    /// Per state input: its sequence-cache policy (null = fixed capacity).
    state_policies: []?SequenceCachePolicy,
    /// Per output: the snapshot handed out since the last run (`none` if none),
    /// held by the session; and a record from an earlier run nobody else holds,
    /// kept to be reused rather than leaving a new record per run in the
    /// context's store.
    exports: []TensorId,
    spare_exports: []TensorId,
    /// Tokens consumed so far by position auto-management.
    position_tokens: u64 = 0,
    pending_position_advance: u64 = 0,
    ran: bool = false,
    symbol_bindings: []?u64,
    symbol_values: []u64,
    input_shapes: []usize,

    const Self = @This();

    pub fn init(model: *Model) api_errors.ApiError!Self {
        const allocator = model.allocator;
        const n_in = model.input_signatures.len;
        const n_out = model.output_signatures.len;

        const store = try allocator.create(StorageManager);
        errdefer allocator.destroy(store);
        store.* = .initChild(allocator, .session, model.store);
        errdefer store.deinit();
        for (model.input_signatures, 0..) |sig, i| {
            const id = try createSlot(store, sig);
            std.debug.assert(id == model.inputSlot(i));
        }
        for (model.output_signatures, 0..) |sig, j| {
            const id = try createSlot(store, sig);
            std.debug.assert(id == model.outputSlot(j));
        }

        var any_policy = false;
        for (model.state_input_policies) |p| any_policy = any_policy or p != null;
        if (any_policy) try store.configureCache(.{ .ram_budget_bytes = std.math.maxInt(usize) });

        var total_rank: usize = 0;
        for (model.input_signatures) |sig| total_rank += sig.dims.len;

        var self: Self = .{
            .allocator = allocator,
            .model = model,
            .store = store,
            .given = &.{},
            .staged = &.{},
            .values = &.{},
            .fed = &.{},
            .values_zero = &.{},
            .slot_ready = &.{},
            .bind_versions = &.{},
            .synced_versions = &.{},
            .state_policies = &.{},
            .exports = &.{},
            .spare_exports = &.{},
            .symbol_bindings = &.{},
            .symbol_values = &.{},
            .input_shapes = &.{},
        };
        errdefer self.freeArrays();
        self.given = try allocator.alloc(?Tensor, n_in);
        @memset(self.given, null);
        self.staged = try allocator.alloc(TensorId, n_in);
        @memset(self.staged, none);
        self.values = try allocator.alloc(TensorId, n_in);
        @memset(self.values, none);
        self.fed = try allocator.alloc(bool, n_in);
        @memset(self.fed, false);
        self.values_zero = try allocator.alloc(bool, n_in);
        @memset(self.values_zero, false);
        self.slot_ready = try allocator.alloc(bool, n_in);
        @memset(self.slot_ready, false);
        self.bind_versions = try allocator.alloc(u64, n_in);
        @memset(self.bind_versions, 0);
        self.synced_versions = try allocator.alloc(u64, n_in);
        @memset(self.synced_versions, 0);
        self.state_policies = try allocator.dupe(?SequenceCachePolicy, model.state_input_policies);
        self.exports = try allocator.alloc(TensorId, n_out);
        @memset(self.exports, none);
        self.spare_exports = try allocator.alloc(TensorId, n_out);
        @memset(self.spare_exports, none);
        self.symbol_bindings = try allocator.alloc(?u64, model.template.dim_symbol_count);
        self.symbol_values = try allocator.alloc(u64, model.template.dim_symbol_count);
        self.input_shapes = try allocator.alloc(usize, total_rank);

        model.live_sessions += 1;
        return self;
    }

    /// A slot of `sig`'s dtype and rank, without bytes, until a run gives it its
    /// geometry.
    fn createSlot(store: *StorageManager, sig: types_mod.SignatureInfo) api_errors.ApiError!TensorId {
        const shape: [manager_mod.max_rank]usize = @splat(1);
        return store.createTensor(sig.dtype, shape[0..@max(sig.dims.len, 1)], .{ .host_data = false });
    }

    fn freeArrays(self: *Self) void {
        const a = self.allocator;
        a.free(self.given);
        a.free(self.staged);
        a.free(self.values);
        a.free(self.fed);
        a.free(self.values_zero);
        a.free(self.slot_ready);
        a.free(self.bind_versions);
        a.free(self.synced_versions);
        a.free(self.state_policies);
        a.free(self.exports);
        a.free(self.spare_exports);
        a.free(self.symbol_bindings);
        a.free(self.symbol_values);
        a.free(self.input_shapes);
    }

    pub fn deinit(self: *Self) void {
        const root = self.model.store;
        for (self.exports) |id| if (id != none) root.releaseHold(id);
        for (self.spare_exports) |id| if (id != none) root.releaseHold(id);
        self.store.deinit();
        self.allocator.destroy(self.store);
        self.freeArrays();
        self.model.live_sessions -= 1;
        self.* = undefined;
    }

    fn isState(self: *const Self, index: usize) bool {
        return self.model.inputAliasOutputIndex(index) != null;
    }

    /// What feeds input `index` now: what the run was given, else the session's own.
    fn source(self: *const Self, index: usize) ?Tensor {
        if (self.given[index]) |t| return t;
        const id = self.values[index];
        if (id == none) return null;
        const meta = self.store.getConst(id) catch return null;
        return .{ .store = self.store, .id = id, .dtype = meta.dtype, .shape = meta.shape };
    }

    fn bumpBindVersion(self: *Self, index: usize) void {
        self.bind_versions[index] +%= 1;
        if (self.bind_versions[index] == 0) self.bind_versions[index] = 1;
    }

    fn reseedPending(self: *const Self, index: usize) bool {
        const version = self.bind_versions[index];
        return version != 0 and self.synced_versions[index] != version;
    }

    /// The input called `name`; a diagnostic listing the inputs there are if none is.
    fn inputIndex(self: *const Self, name: []const u8) error{InvalidArgument}!usize {
        const m = self.model;
        return m.findInputIndex(name) orelse {
            const diag = diagnostic.current();
            diag.recordUnknownInput(name);
            diag.appendDetail("; this model takes:", .{});
            for (m.input_signatures) |sig| diag.appendDetail(" \"{s}\"", .{sig.name});
            return error.InvalidArgument;
        };
    }

    /// `value` as a tensor input `index` can read: a tensor as it is, a view through
    /// `staged[index]`, which lends the view's bytes or holds them converted. Every
    /// rejection says which input and why. Undo with `returnStaged`.
    fn accept(self: *Self, index: usize, value: Value) api_errors.ExecuteError!Tensor {
        const sig = self.model.input_signatures[index];
        const diag = diagnostic.current();
        const want = host_view.Elem.of(sig.dtype);
        switch (value) {
            .tensor => |t| {
                const code: ?[]const u8 = if (t.store != self.model.store)
                    "ForeignTensor"
                else if (t.dtype != sig.dtype)
                    "InputDTypeMismatch"
                else if (t.shape.len != sig.dims.len)
                    "InputRankMismatch"
                else
                    null;
                if (code) |c| {
                    diag.recordInput(.{ .code = c, .name = sig.name, .want_dtype = @tagName(sig.dtype), .want_rank = sig.dims.len, .got_dtype = @tagName(t.dtype), .got_shape = t.shape });
                    if (std.mem.eql(u8, c, "ForeignTensor")) diag.appendDetail("; the tensor belongs to another context", .{});
                    return error.InvalidArgument;
                }
                return t;
            },
            .view => |given| {
                // The runtime represents a scalar as shape [1]: the same one element.
                var view = given;
                if (view.shape.len == 0) {
                    view.shape = &scalar_shape;
                    view.strides = null;
                }
                const code: ?[]const u8 = if (want == null or !view.elem.convertsTo(want.?))
                    "InputDTypeMismatch"
                else if (view.shape.len != sig.dims.len)
                    "InputRankMismatch"
                else
                    null;
                if (code) |c| {
                    diag.recordInput(.{ .code = c, .name = sig.name, .want_dtype = @tagName(sig.dtype), .want_rank = sig.dims.len, .got_dtype = @tagName(view.elem), .got_shape = view.shape });
                    return error.InvalidArgument;
                }
                const elem = want.?;
                if (self.staged[index] == none) self.staged[index] = try self.store.createTensor(sig.dtype, view.shape, .{ .host_data = false });
                const id = self.staged[index];
                const lendable = view.elem == elem and view.isContiguous() and std.mem.isAligned(@intFromPtr(view.data), elem.bytes());
                if (lendable) {
                    try self.shapeSlot(id, sig.dtype, view.shape);
                    try self.store.lendExternalBytes(id, @constCast(view.data[0 .. view.count() * elem.bytes()]));
                } else {
                    const have = try self.store.getConst(id);
                    if (have.dtype != sig.dtype or !signatures.sameUsize(have.shape, view.shape) or !have.owns_data or have.data.len == 0) {
                        try self.store.reshapeTensor(id, sig.dtype, view.shape, .{ .zero_fill = false });
                    }
                }
                const meta = try self.store.getConst(id);
                const t: Tensor = .{ .store = self.store, .id = id, .dtype = sig.dtype, .shape = meta.shape };
                if (!lendable) t.writeView(self.allocator, view) catch {
                    diag.recordInput(.{ .code = "InputValueOutOfRange", .name = sig.name, .want_dtype = @tagName(sig.dtype), .want_rank = sig.dims.len, .got_dtype = @tagName(view.elem), .got_shape = view.shape });
                    diag.appendDetail("; a value does not fit {s}", .{@tagName(sig.dtype)});
                    return error.InvalidArgument;
                };
                return t;
            },
        }
    }

    /// Stop lending a view's bytes to `staged[index]`: they are the caller's, and
    /// the call that lent them is ending. Bytes it converted stay, for reuse.
    fn returnStaged(self: *Self, index: usize) void {
        const id = self.staged[index];
        if (id == none) return;
        const t = self.store.getConst(id) catch return;
        if (t.device.kind == .cpu and !t.owns_data and t.data.len != 0) self.store.releaseTensorData(id) catch {};
    }

    /// Take a run's inputs: each named once, none of them state (`setState` sets that).
    fn give(self: *Self, inputs: []const Input) api_errors.ExecuteError!void {
        const m = self.model;
        const diag = diagnostic.current();
        for (inputs) |input| {
            const index = try self.inputIndex(input.name);
            const sig = m.input_signatures[index];
            if (self.given[index] != null) {
                diag.recordInput(.{ .code = "InputGivenTwice", .name = sig.name, .want_dtype = @tagName(sig.dtype), .want_rank = sig.dims.len });
                return error.InvalidArgument;
            }
            if (self.isState(index)) {
                diag.recordInput(.{ .code = "StateInput", .name = sig.name, .want_dtype = @tagName(sig.dtype), .want_rank = sig.dims.len });
                diag.appendDetail("; it is recurrent state, which the session carries: set its starting value with set_state", .{});
                return error.InvalidArgument;
            }
            self.given[index] = try self.accept(index, input.value);
        }
    }

    /// Forget what the run was given, and hand back the bytes it borrowed.
    fn takeBack(self: *Self) void {
        for (self.given, 0..) |*g, i| {
            g.* = null;
            self.returnStaged(i);
        }
    }

    /// Set the value state input `name` starts the next run from, copied in: a KV
    /// cache restored or shared from another session, a stream's first carry. Its
    /// shape sets the state's size. Later runs carry the state on from there.
    pub fn setState(self: *Self, name: []const u8, value: Value) api_errors.ExecuteError!void {
        diagnostic.current().clear();
        const index = try self.inputIndex(name);
        const sig = self.model.input_signatures[index];
        if (!self.isState(index)) {
            const diag = diagnostic.current();
            diag.recordInput(.{ .code = "NotState", .name = sig.name, .want_dtype = @tagName(sig.dtype), .want_rank = sig.dims.len });
            diag.appendDetail("; it is not recurrent state: give it to run", .{});
            return error.InvalidArgument;
        }
        const t = try self.accept(index, value);
        defer self.returnStaged(index);
        const id = try self.ownValue(index, sig.dtype, t.shape);
        try model_mod.copyTensorInto(self.allocator, self.store, id, t);
        self.bumpBindVersion(index);
    }

    /// Declare a grow-on-demand or rolling policy for a named io-aliased state input.
    /// Prefer calling before the first run so the policy shapes the initial slot.
    pub fn setStateInputPolicy(self: *Self, name: []const u8, policy: SequenceCachePolicy) api_errors.ApiError!void {
        const m = self.model;
        const index = m.findInputIndex(name) orelse return api_errors.ApiError.InvalidArgument;
        if (!self.store.hasCache()) {
            self.store.configureCache(.{ .ram_budget_bytes = std.math.maxInt(usize) }) catch return api_errors.ApiError.OutOfMemory;
        }
        if (std.meta.activeTag(policy) != .none and
            sequence_cache.settleableSite(m.cache_sites, index, m.role_tokens_index != null) == null)
        {
            return api_errors.ApiError.InvalidArgument;
        }
        self.state_policies[index] = policy;
        if (self.slot_ready[index]) {
            self.store.registerSequenceCachePolicy(m.inputSlot(index), policy) catch return api_errors.ApiError.InvalidArgument;
        }
    }

    /// Whether an io-aliased input's state slot lives on the device. False for
    /// non-aliased or not-yet-sized inputs.
    pub fn stateInputOnDevice(self: *const Self, name: []const u8) bool {
        const index = self.model.findInputIndex(name) orelse return false;
        if (!self.isState(index) or !self.slot_ready[index]) return false;
        const ref = self.store.tensorDevice(self.model.inputSlot(index)) catch return false;
        return ref.kind != .cpu;
    }

    /// Zero every recurrent-state slot, drop a starting value set and not yet run
    /// from, and rewind the position.
    pub fn resetState(self: *Self) api_errors.ExecuteError!void {
        for (self.slot_ready, 0..) |ready, i| {
            self.synced_versions[i] = self.bind_versions[i];
            if (!ready) continue;
            self.store.zeroTensorData(self.model.inputSlot(i)) catch return error.InvalidArgument;
        }
        self.position_tokens = 0;
        self.pending_position_advance = 0;
    }

    /// Tokens consumed so far by position auto-management (0 when disabled or
    /// before the first run). Advances by the tokens-role sequence length after
    /// each successful run.
    pub fn currentPosition(self: *const Self) u64 {
        return self.position_tokens;
    }

    /// Overwrite the auto-tracked position (escape hatch: session restore,
    /// speculative-decode rollback, or re-syncing after manual index binds).
    pub fn setPosition(self: *Self, tokens: u64) void {
        self.position_tokens = tokens;
        self.pending_position_advance = 0;
    }

    /// Run the model on `inputs`, which it reads only during the call. An input it
    /// is not given is zeros (or fails, when the model was loaded without
    /// auto-initialized inputs); position controls not given follow the session's
    /// position.
    pub fn run(self: *Self, inputs: []const Input) api_errors.ExecuteError!void {
        return self.runUnlocking(inputs, null);
    }

    /// `run`, for a caller holding `lock`, the context's: it is let go while the
    /// program executes, so other sessions' runs prepare and execute meanwhile.
    pub fn runUnlocking(self: *Self, inputs: []const Input, lock: ?*std.Io.Mutex) api_errors.ExecuteError!void {
        diagnostic.current().clear();
        const m = self.model;
        const trace = m.trace_runs;
        if (trace) std.debug.print("[aion][run] begin\n", .{});

        defer self.takeBack();
        try self.give(inputs);
        self.retireExports();
        try self.feedPositions(trace);
        try self.feedMissing(trace);
        try self.syncStateSlots();
        try self.settleSequenceCaches();
        if (trace) self.dumpSources();
        try self.resolveBindings();

        // The program is compiled for these shapes against the slots' metadata.
        for (m.input_signatures, 0..) |_, i| {
            if (self.isState(i)) continue;
            const src = self.source(i).?;
            try self.shapeSlot(m.inputSlot(i), src.dtype, src.shape);
        }

        const inst = try m.acquire(self.store, self.symbol_values, self.input_shapes);
        defer m.release(inst);
        if (trace) std.debug.print("[aion][run] steps={d} outputs={d}\n", .{ inst.program.steps.len, inst.program.outputs.len });

        const frame = inst.frame;
        frame.parent = self.store;
        defer frame.parent = m.store;
        defer self.endLoans();

        try self.feedSlots(inst);
        {
            // The program reads only what this run owns (its instance, the session)
            // and weights nothing changes while a program can read them.
            if (lock) |l| std.Io.Threaded.mutexUnlock(l);
            defer if (lock) |l| std.Io.Threaded.mutexLockUncancelable(l);
            inst.run.execute(&inst.program, frame.tensorStore()) catch |e| {
                if (trace) std.debug.print("[aion][run] execute failed: {s}\n", .{@errorName(e)});
                return e;
            };
        }
        try self.collectOutputs(inst);

        if (m.auto_positions_enabled) {
            self.position_tokens += self.pending_position_advance;
            self.pending_position_advance = 0;
        }
        self.ran = true;
        if (trace) std.debug.print("[aion][run] done\n", .{});
    }

    /// Give slot `id` this geometry, keeping it (and its bytes) when it has it.
    fn shapeSlot(self: *Self, id: TensorId, dtype: DType, shape: []const usize) api_errors.ExecuteError!void {
        const meta = try self.store.getConst(id);
        if (meta.dtype == dtype and signatures.sameUsize(meta.shape, shape)) return;
        try self.store.reshapeTensor(id, dtype, shape, .{ .host_data = false });
    }

    /// Fill each non-state input slot for this instance: lend it the source's host
    /// bytes when the program only reads them, else copy them in (to the device,
    /// or to the slot's own host bytes when the program writes the input).
    fn feedSlots(self: *Self, inst: *const Instance) api_errors.ExecuteError!void {
        const m = self.model;
        const view = inst.frame;
        for (m.input_signatures, 0..) |_, i| {
            if (self.isState(i)) continue;
            const slot = m.inputSlot(i);
            const src = self.source(i).?;
            const on_device = (try view.tensorDevice(slot)).kind != .cpu;
            switch (inst.inputs[i]) {
                .unused => {},
                .device => {
                    if (!on_device) {
                        try view.releaseTensorData(slot);
                        try view.allocateOnDevice(slot, m.target.device);
                    }
                    try view.copyTensorData(slot, src.id);
                },
                .lend => {
                    if (on_device) try view.reshapeTensor(slot, src.dtype, src.shape, .{ .host_data = false });
                    try view.lendHostBytes(slot, src.id);
                },
                .copy => try copyOut(view, slot, src.id),
            }
        }
    }

    /// Hand back the host bytes lent to input slots: they are what the run was
    /// given, or the session's own values, which change before the next run. A
    /// slot's own bytes (a copied input) stay for the next run to copy into.
    fn endLoans(self: *Self) void {
        const m = self.model;
        for (m.input_signatures, 0..) |_, i| {
            if (self.isState(i)) continue;
            const slot = m.inputSlot(i);
            const t = self.store.getConst(slot) catch continue;
            if (t.device.kind == .cpu and !t.owns_data and t.data.len != 0) self.store.releaseTensorData(slot) catch {};
        }
    }

    /// Move each output out of the frame into the session, and each recurrent
    /// carry into its state slot. Moving needs the frame to own the bytes and
    /// nothing else to read them; otherwise (an output that is an input or a
    /// weight, one named twice) they are copied.
    fn collectOutputs(self: *Self, inst: *const Instance) api_errors.ExecuteError!void {
        const m = self.model;
        const view = inst.frame;
        const outputs = inst.program.outputs;
        for (outputs, 0..) |src, j| {
            if (m.outputIsAliasedState(j)) continue;
            const dst = m.outputSlot(j);
            const from = self.collected(inst, j, src) orelse src;
            if (from == src and view.ownsId(src)) {
                try view.reshapeLike(dst, src);
                if (try view.moveBacking(dst, src)) continue;
            }
            try copyOut(view, dst, from);
        }
        for (m.output_aliases) |alias| {
            const dst = m.inputSlot(alias.input_index);
            const src = outputs[alias.output_index];
            if (dst == src) continue;
            const from = self.collected(inst, outputs.len, src) orelse src;
            if (from == src and view.ownsId(src) and try view.moveBacking(dst, src)) continue;
            const meta = try view.getConst(from);
            try model_mod.copyTensorInto(self.allocator, view, dst, .{ .store = view, .id = from, .dtype = meta.dtype, .shape = meta.shape });
        }
    }

    /// Where the bytes of program value `src` went if an output before `before`
    /// already took them.
    fn collected(self: *const Self, inst: *const Instance, before: usize, src: TensorId) ?TensorId {
        const m = self.model;
        for (inst.program.outputs[0..before], 0..) |id, k| {
            if (id == src and !m.outputIsAliasedState(k)) return m.outputSlot(k);
        }
        return null;
    }

    /// Copy `src` into `dst` on the host, reshaping `dst` to match. A snapshot
    /// sharing `dst`'s bytes keeps the old ones: the write copies first.
    fn copyOut(view: *StorageManager, dst: TensorId, src: TensorId) api_errors.ExecuteError!void {
        const meta = try view.getConst(src);
        const have = try view.getConst(dst);
        if (have.dtype == meta.dtype and signatures.sameUsize(have.shape, meta.shape) and
            have.device.kind == .cpu and have.data.len != 0)
        {
            return view.copyTensorData(dst, src);
        }
        var dims: [manager_mod.max_rank]usize = undefined;
        @memcpy(dims[0..meta.shape.len], meta.shape);
        try view.reshapeTensor(dst, meta.dtype, dims[0..meta.shape.len], .{ .quant_axis = meta.quant_axis, .block_order = meta.block_order, .zero_fill = false });
        try view.copyTensorData(dst, src);
    }

    /// The most recent run's output `name`, as a host snapshot: later runs never
    /// change it. The session holds it until its next run; hold it yourself
    /// (`Tensor.hold`) to keep it past that.
    pub fn outputTensor(self: *Self, name: []const u8) api_errors.ApiError!Tensor {
        return self.outputTensorUnlocking(name, null);
    }

    /// `outputTensor`, for a caller holding `lock`, the context's: it is let go
    /// while a device output is read back.
    pub fn outputTensorUnlocking(self: *Self, name: []const u8, lock: ?*std.Io.Mutex) api_errors.ApiError!Tensor {
        const index = self.model.findOutputIndex(name) orelse return api_errors.ApiError.InvalidArgument;
        return self.outputAt(index, lock);
    }

    /// The most recent run's output by position (in declared output order). Same
    /// snapshot contract as `outputTensor`.
    pub fn outputTensorAt(self: *Self, index: usize) api_errors.ApiError!Tensor {
        return self.outputAt(index, null);
    }

    fn outputAt(self: *Self, index: usize, lock: ?*std.Io.Mutex) api_errors.ApiError!Tensor {
        const m = self.model;
        if (!self.ran or index >= m.output_signatures.len) return api_errors.ApiError.InvalidArgument;
        const root = m.store;
        if (self.exports[index] == none) {
            const slot = if (m.output_alias_input_indices[index] != types_mod.invalid_alias_index)
                m.inputSlot(m.output_alias_input_indices[index])
            else
                m.outputSlot(index);
            self.exports[index] = try self.snapshot(slot, self.spare_exports[index], lock);
            self.spare_exports[index] = none;
        }
        const id = self.exports[index];
        const meta = try root.getConst(id);
        return .{ .store = root, .id = id, .dtype = meta.dtype, .shape = meta.shape };
    }

    /// A tensor in the context's store with `slot`'s value: its host bytes shared
    /// in place, or a host copy of device bytes. Reuses record `reuse` if given.
    /// The copy runs without `lock`: only this session knows the record yet.
    fn snapshot(self: *Self, slot: TensorId, reuse: TensorId, lock: ?*std.Io.Mutex) api_errors.ApiError!TensorId {
        const root = self.model.store;
        const meta = try self.store.getConst(slot);
        var dims: [manager_mod.max_rank]usize = undefined;
        const shape = dims[0..meta.shape.len];
        @memcpy(shape, meta.shape);
        const opts: manager_mod.Tensor.InitOptions = .{ .quant_axis = meta.quant_axis, .block_order = meta.block_order, .zero_fill = false };
        const on_device = (try self.store.tensorDevice(slot)).kind != .cpu;

        if (!on_device) {
            const shared = try self.store.shareHostBytes(slot);
            defer shared.shared.release();
            if (reuse != none) {
                var view_opts = opts;
                view_opts.host_data = false;
                try root.reshapeTensor(reuse, meta.dtype, shape, view_opts);
                try root.viewShared(reuse, shared.bytes, shared.shared);
                return reuse;
            }
            const id = try root.createSharedTensor(meta.dtype, shape, shared.bytes, shared.shared, opts);
            root.trackHolders(id);
            return id;
        }
        const id = if (reuse != none) blk: {
            try root.reshapeTensor(reuse, meta.dtype, shape, opts);
            break :blk reuse;
        } else blk: {
            const fresh = try root.createTensor(meta.dtype, shape, opts);
            root.trackHolders(fresh);
            break :blk fresh;
        };
        if (lock) |l| std.Io.Threaded.mutexUnlock(l);
        defer if (lock) |l| std.Io.Threaded.mutexLockUncancelable(l);
        try self.store.copyTensorData(id, slot);
        return id;
    }

    /// Let go of the last run's snapshots. One only the session holds keeps its
    /// record for the next run's snapshot but drops its bytes, so the output
    /// buffer it shared can be written again without a copy.
    fn retireExports(self: *Self) void {
        const root = self.model.store;
        for (self.exports, self.spare_exports) |*id, *spare| {
            if (id.* == none) continue;
            const t = root.getConst(id.*) catch {
                id.* = none;
                continue;
            };
            if ((t.holders orelse 0) <= 1) {
                root.releaseTensorData(id.*) catch {};
                spare.* = id.*;
            } else {
                root.releaseHold(id.*);
            }
            id.* = none;
        }
    }

    /// Execute, then return output `index` as a Tensor handle.
    pub fn runOutputTensor(self: *Self, inputs: []const Input, index: usize) api_errors.ExecuteError!Tensor {
        try self.run(inputs);
        return self.outputTensorAt(index) catch error.InvalidArgument;
    }

    // --- Feeding inputs -------------------------------------------------------

    /// Write position controls (cache write index, visible end, positions) into
    /// the session's own tensors from the tracked position and the tokens input's
    /// length. A control the run was given is the caller's.
    fn feedPositions(self: *Self, trace: bool) api_errors.ExecuteError!void {
        @memset(self.fed, false);
        const m = self.model;
        if (!m.auto_positions_enabled) return;
        const ti = m.role_tokens_index.?;
        const tokens = self.source(ti) orelse return; // nothing to derive from
        const tokens_role = m.input_roles[ti].?;
        if (tokens_role.axis == package_file.input_role_no_axis or tokens_role.axis >= tokens.shape.len) return error.InvalidArgument;

        const new_tokens: u64 = @intCast(tokens.shape[tokens_role.axis]);
        const batch: usize = if (tokens.shape.len >= 2) tokens.shape[0] else 1;
        if (self.position_tokens + new_tokens > std.math.maxInt(i32)) return error.InvalidArgument;
        const pos: i32 = @intCast(self.position_tokens);
        const end: i32 = @intCast(self.position_tokens + new_tokens);

        if (trace) std.debug.print("[aion][run] auto positions: pos={d} new_tokens={d} batch={d}\n", .{ pos, new_tokens, batch });

        var small: [8]i32 = undefined;
        if (m.role_write_index_index) |wi| {
            if (m.input_signatures[wi].dims.len != 1) return error.InvalidArgument;
            const vals = if (batch <= small.len) small[0..batch] else try self.allocator.alloc(i32, batch);
            defer if (batch > small.len) self.allocator.free(vals);
            @memset(vals, pos);
            try self.feedControl(wi, &[_]usize{batch}, vals);
        }
        if (m.role_visible_end_index) |vi| {
            if (m.input_signatures[vi].dims.len != 1) return error.InvalidArgument;
            const vals = if (batch <= small.len) small[0..batch] else try self.allocator.alloc(i32, batch);
            defer if (batch > small.len) self.allocator.free(vals);
            @memset(vals, end);
            try self.feedControl(vi, &[_]usize{batch}, vals);
        }
        if (m.role_positions_index) |pi| {
            const sig = m.input_signatures[pi];
            const n: usize = @intCast(new_tokens);
            const rows: usize = if (sig.dims.len == 2) batch else if (sig.dims.len == 1) 1 else return error.InvalidArgument;
            const vals = try self.allocator.alloc(i32, rows * n);
            defer self.allocator.free(vals);
            for (0..rows) |r| {
                for (0..n) |s| vals[r * n + s] = pos + @as(i32, @intCast(s));
            }
            if (sig.dims.len == 2) {
                try self.feedControl(pi, &[_]usize{ rows, n }, vals);
            } else {
                try self.feedControl(pi, &[_]usize{n}, vals);
            }
        }

        self.pending_position_advance = new_tokens;
    }

    fn feedControl(self: *Self, index: usize, shape: []const usize, vals: []const i32) api_errors.ExecuteError!void {
        if (self.given[index] != null) return;
        const id = try self.ownValue(index, .i32, shape);
        const meta = try self.store.getConst(id);
        const t: Tensor = .{ .store = self.store, .id = id, .dtype = .i32, .shape = meta.shape };
        t.write(vals) catch return error.InvalidArgument;
        self.fed[index] = true;
        self.values_zero[index] = false;
    }

    /// The session's own tensor for input `index`, with this geometry. Contents
    /// are zero when it is (re)made and otherwise what was last written.
    fn ownValue(self: *Self, index: usize, dtype: DType, shape: []const usize) api_errors.ExecuteError!TensorId {
        const cur = self.values[index];
        if (cur != none) {
            const meta = try self.store.getConst(cur);
            if (meta.dtype == dtype and signatures.sameUsize(meta.shape, shape) and try self.store.tensorHasBacking(cur)) return cur;
            try self.store.reshapeTensor(cur, dtype, shape, .{});
            self.values_zero[index] = true;
            return cur;
        }
        const id = try self.store.createTensor(dtype, shape, .{});
        self.values[index] = id;
        self.values_zero[index] = true;
        return id;
    }

    /// The shape input `index` is known to have this run before any sizing: what
    /// the run was given, a control fed this run, or a state input's seed (state is
    /// part of the session, so its shape holds from run to run).
    fn knownShape(self: *const Self, index: usize) ?[]const usize {
        if (self.given[index]) |t| return t.shape;
        if (self.fed[index] or (self.isState(index) and self.values[index] != none)) {
            return (self.store.getConst(self.values[index]) catch return null).shape;
        }
        return null;
    }

    /// Feed every input nothing else feeds with zeros, shaped from the symbols the
    /// others determine (and load-time defaults for the rest). A state input needs
    /// only the shape: its slot starts zeroed, and its state then carries.
    fn feedMissing(self: *Self, trace: bool) api_errors.ExecuteError!void {
        const m = self.model;
        var any = false;
        for (m.input_signatures, 0..) |_, i| any = any or self.knownShape(i) == null;
        if (!any) return;

        if (!m.auto_init_inputs) {
            for (m.input_signatures, 0..) |sig, i| {
                if (self.knownShape(i) != null) continue;
                diagnostic.current().recordInput(.{ .code = "InputMissing", .name = sig.name, .want_dtype = @tagName(sig.dtype), .want_rank = sig.dims.len });
                return error.InvalidArgument;
            }
        }

        @memset(self.symbol_bindings, null);
        const diag = diagnostic.current();
        for (m.input_signatures, 0..) |sig, i| {
            const shape = self.knownShape(i) orelse continue;
            if (shape.len != sig.dims.len) {
                diag.recordInput(.{ .code = "InputRankMismatch", .name = sig.name, .want_dtype = @tagName(sig.dtype), .want_rank = sig.dims.len, .got_shape = shape });
                return error.InvalidArgument;
            }
            for (shape, 0..) |dim, d| {
                signatures.bindInputDim(m.template, m.template.inputDims(i)[d], @intCast(dim), self.symbol_bindings) catch {
                    diag.recordInput(.{ .code = "InputShapeMismatch", .name = sig.name, .want_dtype = @tagName(sig.dtype), .want_rank = sig.dims.len, .got_shape = shape, .axis = d });
                    diag.appendDetail(" with the shape this model was compiled for, or with another input", .{});
                    return error.InvalidArgument;
                };
            }
        }
        for (self.symbol_bindings, 0..) |*sym, k| {
            if (sym.* == null) sym.* = m.symbol_defaults[k];
        }

        for (m.input_signatures, 0..) |sig, i| {
            if (self.knownShape(i) != null) continue;
            var buf: [manager_mod.max_rank]usize = undefined;
            const shape = self.boundShape(i, &buf) orelse {
                diag.recordInput(.{ .code = "InputNotSized", .name = sig.name, .want_dtype = @tagName(sig.dtype), .want_rank = sig.dims.len });
                diag.appendDetail("; no input the run was given determines its size: give it", .{});
                return error.InvalidArgument;
            };
            if (self.isState(i)) {
                self.values[i] = try self.store.createTensorMetadata(sig.dtype, shape, .{});
            } else {
                const id = try self.ownValue(i, sig.dtype, shape);
                // A value last used for position controls holds them; zero it.
                if (!self.values_zero[i]) {
                    self.store.zeroTensorData(id) catch return error.InvalidArgument;
                    self.values_zero[i] = true;
                }
            }
            if (trace) std.debug.print("[aion][run] auto-init input '{s}' dtype={s} shape={any}\n", .{ sig.name, @tagName(sig.dtype), shape });
        }
    }

    // --- Recurrent state ------------------------------------------------------

    /// Size each state slot for its seed and move the seed in when one is owed.
    fn syncStateSlots(self: *Self) api_errors.ExecuteError!void {
        const m = self.model;
        for (m.input_signatures, 0..) |_, i| {
            if (!self.isState(i)) continue;
            const src = self.source(i) orelse return error.InvalidArgument;
            const slot = m.inputSlot(i);
            if (!self.slot_ready[i]) {
                try self.makeStateSlot(i, src.shape);
            } else if (self.reseedPending(i)) {
                const meta = try self.store.getConst(slot);
                // A seed of another capacity replaces the slot: copies need equal shapes.
                if (!signatures.sameUsize(meta.shape, src.shape)) try self.makeStateSlot(i, src.shape);
            }
            if (self.reseedPending(i)) {
                try model_mod.copyTensorInto(self.allocator, self.store, slot, src);
                try self.store.releaseTensorData(src.id);
                self.synced_versions[i] = self.bind_versions[i];
            }
        }
    }

    /// (Re)make state slot `index` zeroed at `shape`, under its cache policy, and
    /// on the device when the model runs there and it fits one buffer.
    fn makeStateSlot(self: *Self, index: usize, shape: []const usize) api_errors.ExecuteError!void {
        const m = self.model;
        const slot = m.inputSlot(index);
        try self.store.reshapeTensor(slot, m.input_signatures[index].dtype, shape, .{});
        if (self.state_policies[index]) |pol| {
            self.store.registerSequenceCachePolicy(slot, pol) catch return error.InvalidArgument;
        }
        self.slot_ready[index] = true;

        if (m.target.device.kind == .cpu) return;
        const mem = self.store.deviceMemoryFor(m.target.device) orelse return;
        const info = m.input_signatures[index].dtype.info();
        if (info.is_quantized) return;
        var bytes: u64 = info.block_bytes;
        for (shape) |d| bytes *= d;
        if (bytes > mem.maxBindingBytes()) return; // over the device's per-buffer ceiling
        self.store.moveTensor(slot, m.target.device, mem) catch return;
    }

    fn stateResizable(self: *const Self, index: usize) bool {
        if (self.state_policies[index]) |pol| return std.meta.activeTag(pol) != .none;
        return false;
    }

    /// Give every managed sequence cache the physical rows this run appends, before
    /// symbols are resolved: capacity is part of the specialization key, so a slot
    /// grown after compilation would leave the program describing a shape the
    /// store no longer has (see `model/sequence_cache.zig`).
    fn settleSequenceCaches(self: *Self) api_errors.ExecuteError!void {
        const m = self.model;
        if (m.cache_sites.len == 0) return;
        const token_width = self.tokenRoleWidth();

        // Every managed cache in a model shares one write-index input in practice,
        // and reading it is a tensor read. Read it once per distinct input rather
        // than once per site: a 30-cache model runs this on every decode step.
        var starts_input: u32 = sequence_cache.no_input;
        var starts_len: usize = 0;
        var stack_starts: [64]usize = undefined;
        var heap_starts: ?[]usize = null;
        defer if (heap_starts) |buf| self.allocator.free(buf);
        var starts: []usize = stack_starts[0..0];

        for (m.cache_sites) |site| {
            const index: usize = site.cache_input;
            const policy = self.state_policies[index] orelse continue;
            if (std.meta.activeTag(policy) == .none) continue;
            // A policy only survives load when its site is sizable; a second,
            // unsizable append into the same cache would break that promise.
            if (site.start_input == sequence_cache.no_input) return error.InvalidArgument;

            const append_len: usize = if (site.width_input == sequence_cache.no_input)
                token_width orelse return error.InvalidArgument
            else
                self.appendWidthOf(site.width_input) orelse return error.InvalidArgument;
            if (append_len == 0) continue;

            const slot = m.inputSlot(index);
            const meta = self.store.getConst(slot) catch return error.InvalidArgument;
            if (meta.rank != 4 or meta.shape[0] == 0 or meta.shape[1] == 0) return error.InvalidArgument;
            const batch: usize = meta.shape[0];

            if (site.start_input != starts_input or starts_len != batch) {
                if (batch > stack_starts.len) {
                    if (heap_starts) |buf| self.allocator.free(buf);
                    heap_starts = self.allocator.alloc(usize, batch) catch return error.OutOfMemory;
                    starts = heap_starts.?;
                } else {
                    starts = stack_starts[0..batch];
                }
                try self.appendStarts(site.start_input, starts);
                starts_input = site.start_input;
                starts_len = batch;
            }

            const retention: sequence_cache.Retention = switch (policy) {
                .rolling => |r| .{ .bounded = r.history_tokens },
                else => .all,
            };
            var required: usize = 0;
            for (starts) |start| {
                required = @max(required, try sequence_cache.requiredCapacity(retention, start, append_len));
            }
            if (required > meta.shape[sequence_cache.time_axis]) {
                try self.growSequenceCache(slot, policy, required, starts);
            }
        }
    }

    /// Grow geometrically past `required` so a token-at-a-time session pays for
    /// growth O(log capacity) times, then rehash rolling rows onto the new modulus.
    fn growSequenceCache(
        self: *Self,
        slot: TensorId,
        policy: SequenceCachePolicy,
        required: usize,
        starts: []const usize,
    ) api_errors.ExecuteError!void {
        const meta = self.store.getConst(slot) catch return error.InvalidArgument;
        const growth: [2]usize = switch (policy) {
            .rolling => .{ 2, 1 },
            .growable => |g| .{ g.growth_numerator, g.growth_denominator },
            .none => unreachable,
        };
        var target = meta.shape[sequence_cache.time_axis];
        while (target < required) {
            target = StorageManager.growTarget(target, growth[0], growth[1]) catch return error.InvalidArgument;
        }
        // Capacity is part of the specialization key, so EVERY distinct capacity a
        // session sees costs a full graph compile. A 3/2 factor would compile at 48,
        // 72, 108, 162 ...; even doubling from a small initial capacity compiled five
        // times in a 300-token run. Quantize to a power of two AND never grow by less
        // than 4x, which bounds a 32 -> 2048 session to three shapes. The extra rows
        // are far cheaper than the compiles they avoid.
        target = @max(
            std.math.ceilPowerOfTwo(usize, target) catch return error.InvalidArgument,
            std.math.mul(usize, meta.shape[sequence_cache.time_axis], 4) catch return error.InvalidArgument,
        );
        switch (policy) {
            .rolling => |r| self.store.ensureRollingCacheCapacity(slot, target, r.history_tokens, starts) catch return error.InvalidArgument,
            .growable => |g| {
                if (g.max_capacity_tokens != 0) {
                    if (required > g.max_capacity_tokens) return error.InvalidArgument;
                    target = @min(target, g.max_capacity_tokens);
                }
                self.store.ensureTensorAxisCapacity(slot, sequence_cache.time_axis, target) catch return error.InvalidArgument;
            },
            .none => unreachable,
        }
    }

    /// Rows appended per invocation when the appended value is produced: one per
    /// token, which is what the `tokens` / `cache_write_index` role pair means.
    fn tokenRoleWidth(self: *const Self) ?usize {
        const m = self.model;
        const index = m.role_tokens_index orelse return null;
        const tokens = self.source(index) orelse return null;
        const role = m.input_roles[index] orelse return null;
        if (role.axis == package_file.input_role_no_axis or role.axis >= tokens.shape.len) return null;
        return tokens.shape[role.axis];
    }

    fn appendWidthOf(self: *const Self, input_index: u32) ?usize {
        const t = self.source(input_index) orelse return null;
        if (t.shape.len != 4) return null;
        return t.shape[sequence_cache.time_axis];
    }

    fn appendStarts(self: *Self, input_index: usize, out: []usize) api_errors.ExecuteError!void {
        var src = self.source(input_index) orelse return error.InvalidArgument;
        // State's current value is in its slot; its source is only the seed.
        if (self.isState(input_index)) src.id = self.model.inputSlot(input_index);
        if (src.dtype != .i32) return error.InvalidArgument;
        const total = src.elemCount() catch return error.InvalidArgument;
        if (total < out.len) return error.InvalidArgument;

        var stack_starts: [64]i32 = undefined;
        var heap_starts: ?[]i32 = null;
        defer if (heap_starts) |buf| self.allocator.free(buf);

        const starts: []i32 = if (total <= stack_starts.len) blk: {
            const buf = stack_starts[0..total];
            src.read(buf) catch return error.InvalidArgument;
            break :blk buf;
        } else blk: {
            const buf = src.readAlloc(self.allocator, i32) catch return error.InvalidArgument;
            heap_starts = buf;
            break :blk buf;
        };

        for (starts[0..out.len], out) |raw, *dst| {
            if (raw < 0) return error.InvalidArgument;
            dst.* = @intCast(raw);
        }
    }

    // --- Specialization -------------------------------------------------------

    /// Size of axis `d` of input `index` as the graph should see it.
    ///
    /// A managed sequence cache's slot may have grown past its seed. A FREE capacity
    /// axis follows that physical size, which keeps the specialization and the
    /// store describing the same tensor; a constant axis is what the author
    /// declared, and the extra rows stay invisible to the graph.
    fn specializationDim(self: *const Self, index: usize, d: usize) error{InvalidArgument}!usize {
        const src = self.source(index) orelse return error.InvalidArgument;
        if (!self.isState(index) or d != sequence_cache.time_axis or !self.stateResizable(index)) return src.shape[d];
        if (self.model.template.inputDims(index)[d].formula == null) return src.shape[d];
        const meta = self.store.getConst(self.model.inputSlot(index)) catch return error.InvalidArgument;
        if (meta.rank != src.shape.len) return error.InvalidArgument;
        return meta.shape[d];
    }

    /// Input `index`'s shape by the symbols bound so far, or null if one is not.
    fn boundShape(self: *const Self, index: usize, buf: *[manager_mod.max_rank]usize) ?[]const usize {
        const template = self.model.template;
        const dims = template.inputDims(index);
        for (dims, buf[0..dims.len]) |d, *size| {
            size.* = if (template.inputSymbol(d)) |symbol|
                std.math.cast(usize, self.symbol_bindings[symbol] orelse return null) orelse return null
            else
                d.size;
        }
        return buf[0..dims.len];
    }

    fn resolveBindings(self: *Self) error{InvalidArgument}!void {
        const m = self.model;
        @memset(self.symbol_bindings, null);
        const diag = diagnostic.current();
        var cursor: usize = 0;
        for (m.input_signatures, 0..) |sig, i| {
            const t = self.source(i) orelse {
                diag.recordInput(.{ .code = "InputMissing", .name = sig.name, .want_dtype = @tagName(sig.dtype), .want_rank = sig.dims.len });
                return error.InvalidArgument;
            };
            const dims = m.template.inputDims(i);
            for (0..t.shape.len) |d| {
                const dim = self.specializationDim(i, d) catch {
                    diag.recordInput(.{ .code = "InputShapeMismatch", .name = sig.name, .want_dtype = @tagName(sig.dtype), .want_rank = sig.dims.len, .got_dtype = @tagName(t.dtype), .got_shape = t.shape, .axis = d });
                    return error.InvalidArgument;
                };
                signatures.bindInputDim(m.template, dims[d], @intCast(dim), self.symbol_bindings) catch {
                    diag.recordInput(.{ .code = "InputShapeMismatch", .name = sig.name, .want_dtype = @tagName(sig.dtype), .want_rank = sig.dims.len, .got_dtype = @tagName(t.dtype), .got_shape = t.shape, .axis = d });
                    diag.appendDetail(" with the shape this model was compiled for", .{});
                    return error.InvalidArgument;
                };
                self.input_shapes[cursor] = dim;
                cursor += 1;
            }
        }
        for (self.symbol_bindings, 0..) |value, idx| self.symbol_values[idx] = value orelse 0;
    }

    fn dumpSources(self: *const Self) void {
        std.debug.print("[aion][run] inputs (name -> dtype/shape):\n", .{});
        for (self.model.input_signatures, 0..) |sig, i| {
            const t = self.source(i) orelse {
                std.debug.print("  - {s}: <none>\n", .{sig.name});
                continue;
            };
            std.debug.print("  - {s}: id={d} dtype={s} shape={any} state={any} own={any}\n", .{ sig.name, t.id, @tagName(t.dtype), t.shape, self.isState(i), self.given[i] == null });
        }
    }
};

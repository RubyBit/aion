// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! A model: what every request against it shares. Its weights, the programs
//! compiled for each shape it has run at, and the backend's per-model caches.
//! Nothing here changes when it runs; a `Session` holds one request's state.
//!
//! Runs of one model may execute at the same time on different threads. Each
//! holds a plan instance (a compiled program, the frame it executes in, and the
//! backend's state for that frame) for the length of its execution, so two runs
//! never share activations. Everything else here, the plan cache included, is
//! changed only by the holder of the context's lock (see `c_api.zig`).
//!
//! The ids a program names come from three layered stores (`storage/manager.zig`):
//! the weights' (the context's store), a session's (its inputs, outputs and state,
//! at the same ids in every session), and the program's own frame (activations and
//! outputs). Because every session lays out its tensors the same way, one compiled
//! program serves all of them: a run points the program's frame at the running
//! session's store.

const std = @import("std");
const env_util = @import("../env.zig");

const backend_mod = @import("../backend/backend.zig");
const graph_mod = @import("../graph/graph.zig");
const dim_mod = @import("../graph/dim.zig");
const program_mod = @import("../graph/program.zig");
const executable = @import("../runtime/executable.zig");
const package_file = @import("../storage/aion_file.zig");
const manager_mod = @import("../storage/manager.zig");

const api_errors = @import("errors.zig");

const lease = @import("../graph/program/lease.zig");
const template_mod = @import("../graph/template.zig");
const api_package_export = @import("package_export.zig");

const types_mod = @import("model/types.zig");
const signatures = @import("model/signatures.zig");
const retarget = @import("model/retarget.zig");
const params_mod = @import("model/params.zig");
const sequence_cache = @import("model/sequence_cache.zig");
const session_mod = @import("session.zig");

pub const Session = session_mod.Session;
pub const Tensor = types_mod.Tensor;
pub const StorageManager = types_mod.StorageManager;
pub const TensorId = types_mod.TensorId;
pub const DeviceRef = types_mod.DeviceRef;
pub const SequenceCachePolicy = types_mod.SequenceCachePolicy;
pub const DType = types_mod.DType;
pub const Target = types_mod.Target;
pub const Params = params_mod.Params;
pub const no_param = params_mod.invalid;
pub const Package = types_mod.Package;
pub const SignatureInfo = types_mod.SignatureInfo;
pub const IoAliasInfo = types_mod.IoAliasInfo;
pub const LoadModelOptions = types_mod.LoadModelOptions;
pub const CacheOptions = types_mod.CacheOptions;
pub const CacheGrowth = types_mod.CacheGrowth;

/// Owns the records borrowed by a model template: either a parsed package or a compiled
/// snapshot. Downstream specialization uses the template uniformly.
pub const TemplateOwner = union(enum) {
    package: Package,
    parts: api_package_export.Parts,

    pub fn template(self: *const TemplateOwner) template_mod.Template {
        return switch (self.*) {
            .package => |*p| .{
                .values = p.values,
                .nodes = p.nodes,
                .regions = p.regions,
                .inputs = &.{}, // filled by `init` from the signatures
                .outputs = &.{},
                .dim_exprs = p.dim_exprs,
                .dim_symbol_count = p.dim_symbols.len,
            },
            .parts => |*parts| parts.view(),
        };
    }

    fn values(self: *const TemplateOwner) []const package_file.ValueRecord {
        return switch (self.*) {
            .package => |*p| p.values,
            .parts => |*parts| parts.values,
        };
    }

    fn namedInputs(self: *const TemplateOwner) []const package_file.NamedValue {
        return switch (self.*) {
            .package => |*p| p.inputs,
            .parts => |*parts| parts.inputs,
        };
    }

    fn namedOutputs(self: *const TemplateOwner) []const package_file.NamedValue {
        return switch (self.*) {
            .package => |*p| p.outputs,
            .parts => |*parts| parts.outputs,
        };
    }

    fn debugNames(self: *const TemplateOwner) []const package_file.DebugName {
        return switch (self.*) {
            .package => |*p| p.debug_names,
            .parts => |*parts| parts.debug_names,
        };
    }

    fn dimSymbols(self: *const TemplateOwner) []const package_file.DimSymbol {
        return switch (self.*) {
            .package => |*p| p.dim_symbols,
            .parts => |*parts| parts.dim_symbols,
        };
    }

    fn ioAliases(self: *const TemplateOwner) []const package_file.IoAlias {
        return switch (self.*) {
            .package => |*p| p.io_aliases,
            .parts => |*parts| parts.io_aliases,
        };
    }

    fn inputRoles(self: *const TemplateOwner) []const package_file.InputRole {
        return switch (self.*) {
            .package => |*p| p.input_roles,
            .parts => |*parts| parts.input_roles,
        };
    }

    fn deinit(self: *TemplateOwner, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .package => |*p| p.deinit(),
            .parts => |*parts| parts.deinit(allocator),
        }
    }
};

/// How a plan reads a public input.
/// - `lend`: on the host, only read: the program reads the caller's bytes in place.
/// - `copy`: on the host, and the program writes it (a loop carry runs in it), so
///   it gets a private copy: a run never writes what the caller handed it.
/// - `device`: on the device: uploaded for the run.
pub const InputUse = enum { unused, lend, copy, device };

/// Whether any step of `program`, at the top level or in a block, writes `id`.
fn programWrites(program: *const program_mod.Program, id: TensorId) bool {
    if (stepsWrite(program.steps, id)) return true;
    for (program.blocks) |block| {
        if (stepsWrite(block.steps, id)) return true;
    }
    return false;
}

fn stepsWrite(steps: []const executable.PlacedStep, id: TensorId) bool {
    for (steps) |placed| {
        var op = placed.op;
        const uses = executable.tensorUses(&op);
        for (uses.slice()) |u| {
            if (u.id.* == id and u.access != .read) return true;
        }
    }
    return false;
}

/// One compilation of a plan: its program, the frame a run executes it in (the
/// program's activations and outputs, with their workspace), and the backend's
/// state for that frame. A run holds an instance for its whole execution; when
/// every instance of a plan is busy, the plan compiles another.
pub const Instance = struct {
    program: program_mod.Program,
    /// Its parent is the running session's store during a run and the weights'
    /// store otherwise.
    frame: *StorageManager,
    run: backend_mod.Run,
    /// Per public input: how the program reads it (see `InputUse`).
    inputs: []InputUse,
    busy: bool = false,
};

/// One specialization: the input shapes it serves, and the instances compiled
/// for them.
pub const Plan = struct {
    symbol_values: []u64,
    input_shapes: []usize,
    instances: std.ArrayList(*Instance) = .empty,
    /// The workspace one instance needs.
    workspace_bytes: usize,
    last_used: u64 = 0,

    fn busy(self: *const Plan) bool {
        for (self.instances.items) |inst| if (inst.busy) return true;
        return false;
    }
};

pub const Model = struct {
    allocator: std.mem.Allocator,
    backend: backend_mod.Backend,
    /// The weights' store: the context's, shared with its other models and the
    /// caller's tensors. Every session's store is layered on it.
    store: *StorageManager,
    /// The backend's per-model state (packed weights, residency), kept across runs
    /// and shared by every session.
    exec: backend_mod.Session,
    /// Compilation and execution device, weight layout, and optimization policy.
    /// On a GPU, recurrent-state slots also live on the device.
    target: Target,
    /// The model's graph before its free dims are known, and whatever owns its records.
    template: template_mod.Template,
    template_owner: TemplateOwner,
    /// This model's weights, keyed by graph value. One representation for both sources
    /// (see `model/params.zig`). Programs are compiled per shape and can be evicted, so
    /// this, not any one program, is what keeps the weights alive.
    params: Params,
    input_signatures: []SignatureInfo,
    output_signatures: []SignatureInfo,
    output_aliases: []IoAliasInfo,
    input_alias_output_indices: []u32,
    output_alias_input_indices: []u32,
    auto_init_inputs: bool,
    /// Per input: the sequence-cache policy a new session starts with (load-time
    /// cache options and package roles). Sessions may override theirs.
    state_input_policies: []?SequenceCachePolicy,
    /// Per-input package-declared role (null = none). Records copied at init.
    input_roles: []?package_file.InputRole,
    /// Every `SequenceAppend` site whose cache is a public input, in public-input
    /// terms so a session can size caches before specialization.
    cache_sites: []sequence_cache.Site,
    /// Input indices of the singleton control roles (null when absent).
    role_tokens_index: ?usize,
    role_positions_index: ?usize,
    role_write_index_index: ?usize,
    role_visible_end_index: ?usize,
    /// True when position auto-management is active (roles present + opt-in).
    auto_positions_enabled: bool,
    /// Per-dim-symbol default used only to size inputs nobody bound (a free cache
    /// capacity symbol from `LoadModelOptions.cache`). null = no default.
    symbol_defaults: []?u64,
    plans: std.ArrayList(*Plan) = .empty,
    plan_budget_bytes: usize,
    plan_workspace_bytes: usize = 0,
    plan_clock: u64 = 0,
    plan_builds: u64 = 0,
    plan_evictions: u64 = 0,
    /// Sessions not yet destroyed. A model outlives its sessions.
    live_sessions: usize = 0,
    trace_runs: bool = false,

    const Self = @This();

    pub fn deinit(self: *Self) void {
        std.debug.assert(self.live_sessions == 0);
        for (self.plans.items) |plan| self.destroyPlan(plan);
        self.plans.deinit(self.allocator);
        self.exec.deinit();
        self.params.deinit(self.allocator, self.store);
        self.allocator.free(self.input_signatures);
        self.allocator.free(self.output_signatures);
        self.allocator.free(self.output_aliases);
        self.allocator.free(self.input_alias_output_indices);
        self.allocator.free(self.output_alias_input_indices);
        self.allocator.free(self.state_input_policies);
        self.allocator.free(self.input_roles);
        self.allocator.free(self.cache_sites);
        self.allocator.free(self.symbol_defaults);
        self.allocator.free(@constCast(self.template.inputs));
        self.allocator.free(@constCast(self.template.outputs));
        self.template_owner.deinit(self.allocator);
        self.* = undefined;
    }

    /// A new request against this model: its own inputs, outputs, and recurrent
    /// state, sharing the weights and compiled programs. Destroy it before the model.
    pub fn createSession(self: *Self) api_errors.ApiError!Session {
        return Session.init(self);
    }

    /// Write an input's or output's axis the way it would be typed: `12`, `T`, `T // 2`.
    pub fn writeDim(self: *const Self, d: package_file.Dim, w: *std.Io.Writer) (error{InvalidArgument} || std.Io.Writer.Error)!void {
        if (d.formula) |f| if (f >= self.template.dim_exprs.len) return error.InvalidArgument;
        return dim_mod.write(d, self.template.dim_exprs, self.template_owner.dimSymbols(), w);
    }

    pub fn inputNames(self: *const Self) []const SignatureInfo {
        return self.input_signatures;
    }

    pub fn outputNames(self: *const Self) []const SignatureInfo {
        return self.output_signatures;
    }

    pub fn outputAliases(self: *const Self) []const IoAliasInfo {
        return self.output_aliases;
    }

    pub fn outputCount(self: *const Self) usize {
        return self.output_signatures.len;
    }

    /// Whether output `index` is io-aliased recurrent state (a `next_*` carry the
    /// runtime already writes back into its input slot). Lets bindings skip
    /// copying carried state out by default.
    pub fn outputIsAliasedState(self: *const Self, index: usize) bool {
        if (index >= self.output_alias_input_indices.len) return false;
        return self.output_alias_input_indices[index] != types_mod.invalid_alias_index;
    }

    pub fn findInputIndex(self: *const Self, name: []const u8) ?usize {
        for (self.input_signatures, 0..) |sig, idx| {
            if (std.mem.eql(u8, sig.name, name)) return idx;
        }
        return null;
    }

    pub fn findOutputIndex(self: *const Self, name: []const u8) ?usize {
        for (self.output_signatures, 0..) |sig, idx| {
            if (std.mem.eql(u8, sig.name, name)) return idx;
        }
        return null;
    }

    pub fn inputAliasOutputIndex(self: *const Self, input_index: usize) ?usize {
        if (input_index >= self.input_alias_output_indices.len) return null;
        const raw = self.input_alias_output_indices[input_index];
        if (raw == types_mod.invalid_alias_index) return null;
        return @intCast(raw);
    }

    /// The id every session gives public input `index`: its first tensors are its
    /// inputs, then its outputs.
    pub fn inputSlot(_: *const Self, index: usize) TensorId {
        return manager_mod.IdRange.session.base() + @as(TensorId, @intCast(index));
    }

    pub fn outputSlot(self: *const Self, index: usize) TensorId {
        return manager_mod.IdRange.session.base() + @as(TensorId, @intCast(self.input_signatures.len + index));
    }

    /// Return author-provided value names from either the loaded package or compiled
    /// template owner.
    pub fn debugNames(self: *const Self) []const package_file.DebugName {
        return self.template_owner.debugNames();
    }

    /// Return the value index for a debug name, or null if not present.
    pub fn findValueByDebugName(self: *const Self, name: []const u8) ?u32 {
        for (self.template_owner.debugNames()) |entry| {
            if (std.mem.eql(u8, entry.name, name)) return entry.value;
        }
        return null;
    }

    /// Return the store tensor backing parameter `value_index` for either model source.
    fn paramTid(self: *Self, value_index: u32) api_errors.ApiError!TensorId {
        return self.params.get(value_index) orelse api_errors.ApiError.InvalidArgument;
    }

    /// Return an owned, mutable initializer tensor handle.
    /// Fused weights require `overwriteInitializerByValue` because they lack standalone
    /// storage.
    pub fn initializerTensorByValue(self: *Self, value_index: u32) api_errors.ApiError!Tensor {
        const tid: TensorId = try self.paramTid(value_index);
        if (self.store.derivedLocate(tid) != null) return api_errors.ApiError.InvalidArgument;
        const meta = try self.store.getConst(tid);
        return .{ .store = self.store, .id = tid, .dtype = meta.dtype, .shape = meta.shape };
    }

    /// Like `initializerTensorByValue`, but looks up the initializer via a
    /// persisted debug name.
    pub fn initializerTensorByDebugName(self: *Self, debug_name: []const u8) api_errors.ApiError!Tensor {
        const value_index: u32 = self.findValueByDebugName(debug_name) orelse return api_errors.ApiError.InvalidArgument;
        return self.initializerTensorByValue(value_index);
    }

    /// Copy compatible bytes over an initializer without changing tensor IDs or
    /// retargeting compiled programs. Every session sees it from its next run.
    pub fn overwriteInitializerByValue(self: *Self, value_index: u32, src: Tensor) api_errors.ApiError!void {
        if (src.store != self.store) return api_errors.ApiError.InvalidArgument;
        const tid: TensorId = try self.paramTid(value_index);

        // If this weight was fused into a combined tensor, the fused tensor is the
        // canonical store — write through to its sub-region (the original buffer may
        // have been reclaimed). Takes effect next run with no recompile.
        if (self.store.derivedLocate(tid) != null) {
            return self.store.writeDerivedSource(tid, src.id) catch api_errors.ApiError.InvalidArgument;
        }

        if (tid == src.id) return;
        try copyTensorInto(self.allocator, self.store, tid, src);
    }

    pub fn overwriteInitializerByDebugName(self: *Self, debug_name: []const u8, src: Tensor) api_errors.ApiError!void {
        const value_index: u32 = self.findValueByDebugName(debug_name) orelse return api_errors.ApiError.InvalidArgument;
        return self.overwriteInitializerByValue(value_index, src);
    }

    /// Read an initializer into a caller-owned, dtype/shape-compatible `dst`.
    /// Fused weights are materialized from their combined tensor.
    pub fn readInitializerByValue(self: *Self, value_index: u32, dst: Tensor) api_errors.ApiError!void {
        if (dst.store != self.store) return api_errors.ApiError.InvalidArgument;
        const tid: TensorId = try self.paramTid(value_index);

        if (self.store.derivedLocate(tid) != null) {
            return self.store.readDerivedSource(tid, dst.id) catch api_errors.ApiError.InvalidArgument;
        }

        if (tid == dst.id) return;
        const meta = try self.store.getConst(tid);
        const src: Tensor = .{ .store = self.store, .id = tid, .dtype = meta.dtype, .shape = meta.shape };
        try dst.copyFrom(self.allocator, src);
    }

    pub fn readInitializerByDebugName(self: *Self, debug_name: []const u8, dst: Tensor) api_errors.ApiError!void {
        const value_index: u32 = self.findValueByDebugName(debug_name) orelse return api_errors.ApiError.InvalidArgument;
        return self.readInitializerByValue(value_index, dst);
    }

    /// Retarget an initializer in future plans and existing compiled programs.
    /// `new_tensor` must use the same context and have a compatible dtype and shape.
    pub fn retargetInitializerByValue(self: *Self, value_index: u32, new_tensor: Tensor) api_errors.ApiError!void {
        if (new_tensor.store != self.store) return api_errors.ApiError.InvalidArgument;
        const old_tid: TensorId = try self.paramTid(value_index);
        const new_tid: TensorId = new_tensor.id;
        if (old_tid == new_tid) return;
        if (self.store.tensorIsWorkspace(new_tid) catch true) return api_errors.ApiError.InvalidArgument;

        // A derived-away weight isn't referenced by the program (the derived tensor is),
        // so retargeting its id would patch nothing. Write the new contents through
        // its recorded view instead.
        if (self.store.derivedLocate(old_tid) != null) {
            return self.store.writeDerivedSource(old_tid, new_tid) catch api_errors.ApiError.InvalidArgument;
        }

        const ok = try signatures.tensorsHaveCompatibleLayout(self.store, old_tid, new_tid);
        if (!ok) return api_errors.ApiError.InvalidArgument;

        self.params.set(value_index, new_tid);
        // `params` holds every weight it names, so the holds swap too.
        self.store.holdTensor(new_tid);
        self.store.releaseHold(old_tid);
        for (self.plans.items) |plan| for (plan.instances.items) |inst| {
            retarget.retargetProgramTensorIds(&inst.program, old_tid, new_tid);
            // The program now names `new_tid` where it named `old_tid`, and reclaim
            // reads those counts, so they move with the ids.
            self.store.releaseTensor(old_tid);
            self.store.retainTensor(new_tid);
        };
        // The compiled programs now name a tensor the caller supplied, and their
        // placement table still says the weight is device-placed. Honor that
        // table rather than leaving a host tensor wired into a device program.
        self.store.placeTensor(new_tid, self.target.device) catch |err| switch (err) {
            error.OutOfMemory => return api_errors.ApiError.OutOfMemory,
            else => return api_errors.ApiError.InvalidArgument,
        };
    }

    pub fn retargetInitializerByDebugName(self: *Self, debug_name: []const u8, new_tensor: Tensor) api_errors.ApiError!void {
        const value_index: u32 = self.findValueByDebugName(debug_name) orelse return api_errors.ApiError.InvalidArgument;
        return self.retargetInitializerByValue(value_index, new_tensor);
    }

    pub const PlanCacheStats = struct {
        /// Specializations, and their instances across all of them.
        entries: usize,
        instances: usize,
        workspace_bytes: usize,
        budget_bytes: usize,
        builds: u64,
        evictions: u64,
    };

    pub fn planCacheStats(self: *const Self) PlanCacheStats {
        var instances: usize = 0;
        for (self.plans.items) |plan| instances += plan.instances.items.len;
        return .{
            .entries = self.plans.items.len,
            .instances = instances,
            .workspace_bytes = self.plan_workspace_bytes,
            .budget_bytes = self.plan_budget_bytes,
            .builds = self.plan_builds,
            .evictions = self.plan_evictions,
        };
    }

    /// An idle instance of the plan for these shapes, marked busy: compiled now if
    /// no session has run at them yet, or if every instance compiled is running.
    /// `session_store` is the store of the session asking: its tensors carry the
    /// input shapes the program is compiled for. Give it back with `release`.
    pub fn acquire(
        self: *Self,
        session_store: *StorageManager,
        symbol_values: []const u64,
        input_shapes: []const usize,
    ) api_errors.ExecuteError!*Instance {
        self.plan_clock +%= 1;
        const found: ?*Plan = for (self.plans.items) |plan| {
            if (signatures.sameU64(plan.symbol_values, symbol_values) and signatures.sameUsize(plan.input_shapes, input_shapes)) break plan;
        } else null;
        if (found) |plan| {
            plan.last_used = self.plan_clock;
            for (plan.instances.items) |inst| if (!inst.busy) {
                inst.busy = true;
                return inst;
            };
        }

        const inst = try self.buildInstance(session_store, symbol_values, input_shapes);
        errdefer self.destroyInstance(inst);
        self.plan_builds +%= 1;
        const bytes = inst.program.workspace_bytes;
        self.makeRoom(bytes, found);
        try self.placeInstance(inst);

        const plan = found orelse blk: {
            const plan = try self.allocator.create(Plan);
            errdefer self.allocator.destroy(plan);
            const owned_symbols = try self.allocator.dupe(u64, symbol_values);
            errdefer self.allocator.free(owned_symbols);
            plan.* = .{
                .symbol_values = owned_symbols,
                .input_shapes = try self.allocator.dupe(usize, input_shapes),
                .workspace_bytes = bytes,
                .last_used = self.plan_clock,
            };
            break :blk plan;
        };
        errdefer if (found == null) self.destroyPlan(plan);
        try plan.instances.append(self.allocator, inst);
        errdefer _ = plan.instances.pop();
        if (found == null) try self.plans.append(self.allocator, plan);
        self.plan_workspace_bytes += bytes;
        inst.busy = true;
        self.traceStorage("planned");
        return inst;
    }

    /// Hand back an instance `acquire` gave.
    pub fn release(_: *Self, inst: *Instance) void {
        std.debug.assert(inst.busy);
        inst.busy = false;
    }

    /// Evict the least recently used plans no run is using, other than `keep`,
    /// until `bytes` more workspace fits the budget. Protects the actual resource,
    /// not an arbitrary entry count, and keeps one oversized specialization rather
    /// than creating a compile-on-every-run cliff for a shape whose workspace alone
    /// exceeds the budget.
    fn makeRoom(self: *Self, bytes: usize, keep: ?*Plan) void {
        while (self.plan_workspace_bytes + bytes > self.plan_budget_bytes) {
            var oldest: ?usize = null;
            for (self.plans.items, 0..) |plan, idx| {
                if (plan == keep or plan.busy()) continue;
                if (oldest == null or plan.last_used < self.plans.items[oldest.?].last_used) oldest = idx;
            }
            const victim = self.plans.orderedRemove(oldest orelse return);
            self.plan_workspace_bytes -= victim.workspace_bytes * victim.instances.items.len;
            self.destroyPlan(victim);
            self.plan_evictions +%= 1;
        }
    }

    /// Specialize the template for these shapes, bind each public input to the
    /// session slot every session gives it, and compile into a fresh frame.
    fn buildInstance(
        self: *Self,
        session_store: *StorageManager,
        symbol_values: []const u64,
        input_shapes: []const usize,
    ) api_errors.ExecuteError!*Instance {
        const in_ids = try self.allocator.alloc(graph_mod.ValueId, self.input_signatures.len);
        defer self.allocator.free(in_ids);
        const out_ids = try self.allocator.alloc(graph_mod.ValueId, self.output_signatures.len);
        defer self.allocator.free(out_ids);

        var graph = self.template.specialize(
            self.allocator,
            self.params.by_value,
            symbol_values,
            input_shapes,
            in_ids,
            out_ids,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidArgument,
        };
        defer graph.deinit();

        for (in_ids, 0..) |value, i| try graph.bindExternal(value, self.inputSlot(i));
        try graph.setOutputs(out_ids);

        const frame = try self.allocator.create(StorageManager);
        frame.* = .initChild(self.allocator, .plan, session_store);
        errdefer {
            frame.parent = self.store;
            frame.deinit();
            self.allocator.destroy(frame);
        }

        var program = try program_mod.compileGraph(self.allocator, &graph, frame, self.target);
        errdefer {
            for (program.constant_tensors) |tid| self.store.releaseTensorData(tid) catch {};
            program.deinit();
        }
        // The program now exists, which is the only thing this layer knows about weight
        // lifetime: the store decides what that implies (see `graph/program/lease.zig`).
        lease.acquire(self.store, &program) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidArgument,
        };
        errdefer lease.release(self.store, &program);
        frame.parent = self.store;

        const inputs = try self.allocator.alloc(InputUse, self.input_signatures.len);
        errdefer self.allocator.free(inputs);
        for (inputs, 0..) |*use, i| {
            const slot = self.inputSlot(i);
            const place = program.placementOf(slot) orelse {
                use.* = .unused;
                continue;
            };
            use.* = if (place.kind != .cpu) .device else if (programWrites(&program, slot)) .copy else .lend;
        }

        const run = try self.exec.createRun();
        errdefer run.deinit();
        const inst = try self.allocator.create(Instance);
        inst.* = .{ .program = program, .frame = frame, .run = run, .inputs = inputs };
        return inst;
    }

    /// Materialize every device placement the program declares: its workspace and
    /// the weights it reads. A session places its own tensors for each run.
    fn placeInstance(self: *Self, inst: *Instance) api_errors.ExecuteError!void {
        if (self.target.device.kind == .cpu) return;
        const mem = self.store.deviceMemoryFor(self.target.device) orelse return error.InvalidArgument;
        program_mod.materializePlacements(inst.frame, &inst.program, self.target.device, mem) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidArgument,
        };
    }

    fn destroyPlan(self: *Self, plan: *Plan) void {
        for (plan.instances.items) |inst| self.destroyInstance(inst);
        plan.instances.deinit(self.allocator);
        self.allocator.free(plan.symbol_values);
        self.allocator.free(plan.input_shapes);
        self.allocator.destroy(plan);
    }

    fn destroyInstance(self: *Self, inst: *Instance) void {
        std.debug.assert(!inst.busy);
        // Its submitted work may still read the frame being freed.
        inst.run.retireResources();
        inst.run.deinit();
        lease.release(self.store, &inst.program);
        for (inst.program.constant_tensors) |tid| self.store.releaseTensorData(tid) catch {};
        inst.program.deinit();
        inst.frame.parent = self.store;
        inst.frame.deinit();
        self.allocator.destroy(inst.frame);
        self.allocator.free(inst.inputs);
        self.allocator.destroy(inst);
    }

    /// `AION_TRACE_MEMORY` accounting: host bytes owned, host bytes viewed in place
    /// (a mapped file's, which the OS can drop and re-read), and device bytes, for
    /// the weights' store and every plan's frame.
    fn traceStorage(self: *const Self, phase: []const u8) void {
        if (!env_util.flagEnabled("AION_TRACE_MEMORY")) return;
        var totals: [3]usize = .{ 0, 0, 0 };
        accumulate(self.store, &totals);
        var frames: [3]usize = .{ 0, 0, 0 };
        for (self.plans.items) |plan| for (plan.instances.items) |inst| accumulate(inst.frame, &frames);
        std.debug.print(
            "[aion][storage] {s} weights: cpu_owned={d} cpu_viewed={d} gpu={d}; frames: cpu={d} gpu={d}\n",
            .{ phase, totals[0], totals[1], totals[2], frames[0] +| frames[1], frames[2] },
        );
    }

    fn accumulate(store: *const StorageManager, totals: *[3]usize) void {
        for (0..store.tensors.count()) |i| {
            const tensor = store.tensors.get(i);
            if (tensor.backing_owner != null) continue;
            if (tensor.device.kind != .cpu) {
                totals[2] +|= tensor.backing_bytes;
            } else if (tensor.owns_data) {
                totals[0] +|= tensor.backing_bytes;
            } else {
                totals[1] +|= tensor.backing_bytes;
            }
        }
    }

    /// Whether every `SequenceAppend` position is externally available before execution.
    /// In-graph positions require preallocated caches because lazy growth cannot size them.
    fn appendPositionsAreExternal(t: template_mod.Template) bool {
        for (t.nodes) |node| {
            if (!appendPositionIsExternal(t, node)) return false;
        }
        for (t.regions) |region| {
            for (region.nodes) |node| {
                if (!appendPositionIsExternal(t, node)) return false;
            }
        }
        return true;
    }

    fn appendPositionIsExternal(t: template_mod.Template, node: package_file.NodeRecord) bool {
        if (node.op != .SequenceAppend) return true;
        if (node.inputs.len < 3) return true;
        return t.values[node.inputs[2]].source != .produced;
    }

    /// Build a model uniformly from a loaded or compiled template, taking `owner` and
    /// `params` on success.
    pub fn init(
        allocator: std.mem.Allocator,
        backend: backend_mod.Backend,
        store: *StorageManager,
        target: Target,
        owner: TemplateOwner,
        params: Params,
        opts: LoadModelOptions,
    ) api_errors.LoadError!Self {
        const input_signatures = try signatures.buildSignatures(allocator, owner.values(), owner.namedInputs());
        errdefer allocator.free(input_signatures);
        const output_signatures = try signatures.buildSignatures(allocator, owner.values(), owner.namedOutputs());
        errdefer allocator.free(output_signatures);
        // A session lays its inputs and outputs out at fixed ids in its own range.
        if (input_signatures.len + output_signatures.len >= manager_mod.IdRange.size) return error.InvalidArgument;

        // The template needs its public inputs and outputs as value ids; the signatures
        // are that list, named.
        const template_inputs = try allocator.alloc(u32, input_signatures.len);
        errdefer allocator.free(template_inputs);
        for (input_signatures, 0..) |sig, i| template_inputs[i] = sig.value;
        const template_outputs = try allocator.alloc(u32, output_signatures.len);
        errdefer allocator.free(template_outputs);
        for (output_signatures, 0..) |sig, i| template_outputs[i] = sig.value;

        var template = owner.template();
        template.inputs = template_inputs;
        template.outputs = template_outputs;

        const io_aliases = owner.ioAliases();
        const input_roles_src = owner.inputRoles();
        const dim_symbol_count = template.dim_symbol_count;
        // `io_aliases` are an optimization hint (copy outputs back into input slots).
        // Filter incompatible ones so executing never fails on an alias dtype/rank mismatch.
        var valid_alias_count: usize = 0;
        for (io_aliases) |alias| {
            const ii: usize = alias.input;
            const oi: usize = alias.output;
            if (ii >= input_signatures.len or oi >= output_signatures.len) continue;
            if (input_signatures[ii].dtype != output_signatures[oi].dtype) continue;
            if (input_signatures[ii].dims.len != output_signatures[oi].dims.len) continue;
            valid_alias_count += 1;
        }

        const output_aliases = try allocator.alloc(IoAliasInfo, valid_alias_count);
        errdefer allocator.free(output_aliases);

        const input_alias_output_indices = try allocator.alloc(u32, input_signatures.len);
        errdefer allocator.free(input_alias_output_indices);
        @memset(input_alias_output_indices, types_mod.invalid_alias_index);

        const output_alias_input_indices = try allocator.alloc(u32, output_signatures.len);
        errdefer allocator.free(output_alias_input_indices);
        @memset(output_alias_input_indices, types_mod.invalid_alias_index);

        var alias_cursor: usize = 0;
        for (io_aliases) |alias| {
            const ii: usize = alias.input;
            const oi: usize = alias.output;
            if (ii >= input_signatures.len or oi >= output_signatures.len) continue;
            if (input_signatures[ii].dtype != output_signatures[oi].dtype) continue;
            if (input_signatures[ii].dims.len != output_signatures[oi].dims.len) continue;

            if (input_alias_output_indices[ii] != types_mod.invalid_alias_index) return error.InvalidArgument;
            if (output_alias_input_indices[oi] != types_mod.invalid_alias_index) return error.InvalidArgument;
            input_alias_output_indices[ii] = @intCast(oi);
            output_alias_input_indices[oi] = @intCast(ii);

            output_aliases[alias_cursor] = .{
                .input_name = input_signatures[ii].name,
                .output_name = output_signatures[oi].name,
                .input_index = ii,
                .output_index = oi,
            };
            alias_cursor += 1;
        }
        std.debug.assert(alias_cursor == output_aliases.len);

        const state_input_policies = try allocator.alloc(?SequenceCachePolicy, input_signatures.len);
        errdefer allocator.free(state_input_policies);
        @memset(state_input_policies, null);

        const input_roles = try allocator.alloc(?package_file.InputRole, input_signatures.len);
        errdefer allocator.free(input_roles);
        @memset(input_roles, null);
        for (input_roles_src) |role| {
            if (role.input >= input_signatures.len) return error.InvalidArgument;
            input_roles[role.input] = role;
        }

        const symbol_defaults = try allocator.alloc(?u64, dim_symbol_count);
        errdefer allocator.free(symbol_defaults);
        @memset(symbol_defaults, null);

        // Locate the singleton control roles and apply the load-time cache options
        // to role-declared sequence caches (policy + capacity-symbol default).
        var role_tokens_index: ?usize = null;
        var role_positions_index: ?usize = null;
        var role_write_index_index: ?usize = null;
        var role_visible_end_index: ?usize = null;
        for (input_roles, 0..) |role_opt, i| {
            const role = role_opt orelse continue;
            switch (role.kind) {
                .tokens => role_tokens_index = i,
                .positions => role_positions_index = i,
                .cache_write_index => role_write_index_index = i,
                .cache_visible_end => role_visible_end_index = i,
                .sequence_cache => {
                    if (role.capacity_symbol == package_file.invalid_index) continue;
                    if (role.capacity_symbol >= dim_symbol_count) return error.InvalidArgument;
                    if (role.retained_history_tokens != 0) {
                        if (input_signatures[i].dims.len != 4 or role.axis != 1) return error.InvalidArgument;
                        const history: usize = role.retained_history_tokens;
                        state_input_policies[i] = .{ .rolling = .{ .history_tokens = history } };
                        symbol_defaults[role.capacity_symbol] = std.math.add(usize, history, 1) catch return error.InvalidArgument;
                        continue;
                    }
                    if (opts.cache.capacity_tokens == 0) continue;
                    const cap: usize = opts.cache.capacity_tokens;
                    // Lazy growth requires a supported rank-4 layout, package opt-in,
                    // and a host-known write position; otherwise preallocate fully.
                    const growable: ?types_mod.CacheGrowth = opts.cache.growable;
                    if (growable != null and
                        (role.flags & package_file.InputRoleFlags.allow_growable) != 0 and
                        input_signatures[i].dims.len == 4 and role.axis == 1 and
                        appendPositionsAreExternal(template))
                    {
                        const g = growable.?;
                        const initial: usize = @max(1, @min(g.initial_capacity_tokens, cap));
                        state_input_policies[i] = .{ .growable = .{
                            .initial_capacity_tokens = initial,
                            .growth_numerator = g.growth_numerator,
                            .growth_denominator = g.growth_denominator,
                            .max_capacity_tokens = cap,
                        } };
                        symbol_defaults[role.capacity_symbol] = initial;
                    } else {
                        symbol_defaults[role.capacity_symbol] = cap;
                    }
                },
                .state => {},
            }
        }
        // A role-declared growth policy is only honored if the runtime can actually
        // size that cache before specialization; a silently unsized one would
        // under-grow on a backend that never touches the host index.
        const cache_sites = try sequence_cache.collect(allocator, template);
        errdefer allocator.free(cache_sites);
        for (state_input_policies, 0..) |policy_opt, i| {
            const policy = policy_opt orelse continue;
            if (std.meta.activeTag(policy) == .none) continue;
            if (sequence_cache.settleableSite(cache_sites, i, role_tokens_index != null) == null) {
                return error.InvalidArgument;
            }
        }

        const auto_positions_enabled = opts.auto_positions and role_tokens_index != null and
            (role_write_index_index != null or role_visible_end_index != null or role_positions_index != null);

        const exec = try backend.createSession();
        errdefer exec.deinit();

        return .{
            .allocator = allocator,
            .backend = backend,
            .store = store,
            .exec = exec,
            .target = target,
            .template = template,
            .template_owner = owner,
            .params = params,
            .input_signatures = input_signatures,
            .output_signatures = output_signatures,
            .output_aliases = output_aliases,
            .input_alias_output_indices = input_alias_output_indices,
            .output_alias_input_indices = output_alias_input_indices,
            .auto_init_inputs = opts.auto_init_inputs,
            .state_input_policies = state_input_policies,
            .input_roles = input_roles,
            .cache_sites = cache_sites,
            .role_tokens_index = role_tokens_index,
            .role_positions_index = role_positions_index,
            .role_write_index_index = role_write_index_index,
            .role_visible_end_index = role_visible_end_index,
            .auto_positions_enabled = auto_positions_enabled,
            .symbol_defaults = symbol_defaults,
            .plan_budget_bytes = opts.plan_cache_budget_bytes,
            .trace_runs = env_util.flagEnabled("AION_TRACE"),
        };
    }
};

/// Copy `src` into `dst_tid` (same dtype and shape) wherever `dst_tid` lives: a
/// device copy for a device tensor, a packed host copy otherwise.
pub fn copyTensorInto(allocator: std.mem.Allocator, store: *StorageManager, dst_tid: TensorId, src: Tensor) api_errors.ExecuteError!void {
    const on_device = (store.tensorDevice(dst_tid) catch DeviceRef{}).kind != .cpu;
    if (on_device) return store.copyTensorData(dst_tid, src.id);
    const meta = try store.getConst(dst_tid);
    const dst: Tensor = .{ .store = store, .id = dst_tid, .dtype = meta.dtype, .shape = meta.shape };
    return dst.copyFrom(allocator, src);
}

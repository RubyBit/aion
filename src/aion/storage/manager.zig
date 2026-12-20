// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");

const storage_mod = @import("storage.zig");
const cache_mod = @import("cache.zig");
const types = @import("../backend/types.zig");
const tensor_store = @import("../runtime/tensor_store.zig");
const layout = @import("layout.zig");
const dm = @import("../runtime/device_memory.zig");
const derived_mod = @import("derived.zig");
const store_view = @import("manager/store_view.zig");
const fold = @import("manager/fold.zig");
const grow = @import("manager/grow.zig");
const stable_list = @import("../runtime/stable_list.zig");

pub const StorageError = storage_mod.StorageError;
pub const Tensor = storage_mod.Tensor;
pub const SharedBytes = storage_mod.SharedBytes;
pub const DeviceRef = storage_mod.DeviceRef;
pub const DType = types.DType;
pub const Cache = cache_mod.Cache;
pub const CacheConfig = cache_mod.CacheConfig;
pub const CachePolicy = cache_mod.CachePolicy;
pub const SequenceCachePolicy = cache_mod.SequenceCachePolicy;
pub const SequenceCachePolicyInfo = cache_mod.SequenceCachePolicyInfo;
pub const Derived = derived_mod;

/// Opaque handle to a tensor owned by `StorageManager`.
///
/// Stable across internal resizes because it is an index into a pointer table.
pub const TensorId = u32;
/// Most axes a tensor has.
pub const max_rank = storage_mod.INLINE_RANK;

/// Which kind of store a tensor id belongs to. Ids are split into fixed ranges so
/// the stores of one run never collide: a model's weights, a session's inputs, state
/// and outputs, and one compiled plan's activations.
pub const IdRange = enum(u2) {
    model = 0,
    session = 1,
    plan = 2,
    /// No store hands these out.
    none = 3,

    pub const size: TensorId = 1 << 30;

    pub fn base(self: IdRange) TensorId {
        return @as(TensorId, @backingInt(self)) * size;
    }

    pub fn of(id: TensorId) IdRange {
        return @fromBackingInt(@intCast(id / size));
    }
};

/// RAM-only storage manager.
///
/// Owns `Tensor` allocations, with ids in one `IdRange`. A store can be layered on a
/// `parent`, which answers for every id outside its own range. That is how a model's
/// weights stay in one shared store while what a session or a plan adds does not,
/// with every lookup still going through one store handle.
pub const StorageManager = struct {
    allocator: std.mem.Allocator,
    /// Never moves an entry, so a running program may look tensors up while the
    /// holder of the context's lock adds more (see `runtime/stable_list.zig`).
    tensors: stable_list.StableList(*Tensor) = .empty,
    range: IdRange = .model,
    parent: ?*StorageManager = null,
    cache: ?Cache = null,

    /// Weights an optimization pass derived from other weights (see `derived.zig`).
    /// Memoized because model weights are shape-independent: without it every
    /// per-shape recompile would re-derive and leak (tensors free only on `deinit`).
    derived: derived_mod.Table = .{},

    /// Device registry for tensor migration (`moveTensor` / `Tensor.to`). Set by the
    /// owning `Context` via `setDeviceRegistry`. `device_registry[i]` is gpu[i]; the
    /// slice is borrowed (Context owns the backing).
    device_registry: []const DeviceEntry = &[_]DeviceEntry{},

    /// Threads bulk weight work on this store may use (the one-time relayout of a
    /// derived weight). A count, not a pool: the owner of the store sets it from its
    /// own thread budget, and the work spins a pool up only when there is any.
    bulk_threads: usize = 1,

    /// One registered non-cpu device: how to (de)allocate and transfer its buffers.
    pub const DeviceEntry = struct { mem: dm.DeviceMemory };

    const Self = @This();

    fn mapCacheError(err: cache_mod.CacheError) StorageError {
        return switch (err) {
            error.OutOfMemoryRam => StorageError.OutOfMemory,
            else => StorageError.InvalidArgument,
        };
    }

    /// The next capacity a geometric growth schedule asks for. Public because both the
    /// growth path and the store view's `mapSequenceStep` need the same schedule.
    pub fn growTarget(current: usize, num: usize, den: usize) StorageError!usize {
        if (current == 0 or num == 0 or den == 0) return StorageError.InvalidArgument;
        const prod: usize = std.math.mul(usize, current, num) catch return StorageError.InvalidArgument;
        const rounded: usize = std.math.add(usize, prod, den - 1) catch return StorageError.InvalidArgument;
        const next: usize = rounded / den;
        if (next <= current) return std.math.add(usize, current, 1) catch return StorageError.InvalidArgument;
        return next;
    }

    pub fn init(allocator: std.mem.Allocator) Self {
        return .{ .allocator = allocator };
    }

    /// A store of `range` ids layered on `parent`, which answers for any other id.
    pub fn initChild(allocator: std.mem.Allocator, range: IdRange, parent: *StorageManager) Self {
        return .{ .allocator = allocator, .range = range, .parent = parent, .device_registry = parent.device_registry, .bulk_threads = parent.bulk_threads };
    }

    /// Whether `id` is one of this store's own tensors (not its parent's).
    pub fn ownsId(self: *const Self, id: TensorId) bool {
        return IdRange.of(id) == self.range and id - self.range.base() < self.tensors.count();
    }

    /// `id`'s position among this store's own tensors: what per-tensor tables (the
    /// cache's policies) are indexed by. `id` must be one of them.
    pub fn localIndex(self: *const Self, id: TensorId) u32 {
        std.debug.assert(IdRange.of(id) == self.range);
        return id - self.range.base();
    }

    /// The bottom of the parent chain: the store that owns weights and what is
    /// derived from them.
    pub fn root(self: *Self) *Self {
        var cur = self;
        while (cur.parent) |p| cur = p;
        return cur;
    }

    /// The store in the chain that holds `id` itself.
    pub fn ownerOf(self: *Self, id: TensorId) ?*Self {
        var cur: ?*Self = self;
        while (cur) |s| : (cur = s.parent) {
            if (IdRange.of(id) == s.range) return if (id - s.range.base() < s.tensors.count()) s else null;
        }
        return null;
    }

    pub fn rootConst(self: *const Self) *const Self {
        var cur = self;
        while (cur.parent) |p| cur = p;
        return cur;
    }

    pub fn initWithCache(allocator: std.mem.Allocator, cfg: CacheConfig) StorageError!Self {
        var out: Self = .{ .allocator = allocator };
        out.cache = cache_mod.Cache.init(allocator, cfg) catch |e| return mapCacheError(e);
        return out;
    }

    pub fn deinit(self: *Self) void {
        if (self.cache) |*c| c.deinit();
        self.derived.deinit(self.allocator);
        for (0..self.tensors.count()) |i| {
            const t = self.tensors.get(i);
            t.deinit();
            self.allocator.destroy(t);
        }
        self.tensors.deinit(self.allocator);
        self.* = undefined;
    }

    // Derived weights are weights: they and their table live in the root store,
    // whichever layer a compile reaches them through.

    /// A weight already derived from `source` in `order` on `device`.
    pub fn derivedFind(self: *const Self, order: types.QuantBlockOrder, device: DeviceRef, source: TensorId) ?TensorId {
        return self.rootConst().derived.find(order, device, source);
    }

    /// Record `result` as derived from `source`. A source no program reads gives its
    /// bytes up now rather than at the next lease, so deriving never holds a weight twice.
    pub fn derivedRecord(self: *Self, device: DeviceRef, result: TensorId, source: TensorId, view: derived_mod.View) StorageError!void {
        const r = self.root();
        try r.derived.record(r.allocator, device, result, source, view);
        if (r.tensorProgramRefs(source) == 0) r.releaseTensorData(source) catch {};
    }

    /// Where `id`'s bytes live, if a pass folded it into a derived weight.
    pub fn derivedLocate(self: *const Self, id: TensorId) ?derived_mod.Located {
        return self.rootConst().derived.locate(id);
    }

    // Operations over the derived table live in `manager/fold.zig`; these keep them
    // reachable as `mgr.<op>` because that is how every caller reads.

    pub fn writeDerivedSource(self: *Self, id: TensorId, src: TensorId) StorageError!void {
        return fold.writeDerivedSource(self.root(), id, src);
    }

    pub fn readDerivedSource(self: *Self, id: TensorId, dst: TensorId) StorageError!void {
        return fold.readDerivedSource(self.root(), id, dst);
    }

    pub fn unfoldTensor(self: *Self, id: TensorId) StorageError!void {
        return fold.unfoldTensor(self.root(), id);
    }

    pub fn collectDerived(self: *Self) void {
        return fold.collectDerived(self.root());
    }

    /// Give `id` its physical backing on `target`.
    ///
    /// The one way anything says "this tensor belongs on that device": placement,
    /// weight retargeting and the fusion passes all want exactly this.
    /// No-op for a cpu target or a tensor already there. Unified-memory devices keep
    /// the host allocation and alias it inside the device-memory implementation.
    pub fn placeTensor(self: *Self, id: TensorId, target: DeviceRef) StorageError!void {
        if (target.kind == .cpu) return;
        const t = try self.getConst(id);
        if (t.device.eql(target)) return;
        const dev = self.deviceMemoryFor(target) orelse return StorageError.InvalidArgument;
        return self.moveTensor(id, target, dev);
    }

    /// Count one live compiled program as naming `id`.
    ///
    /// Tensor liveness has to be a store-wide fact: a `Context` shares one store between
    /// models, so "does anything still read this weight" is not a question one model can
    /// answer by walking its own specializations. `graph/program/lease.zig` is the only
    /// caller; `collectDerived` is what reads the result. Both halves ignore an id the
    /// store does not hold, so a partly applied batch can only under-count a tensor
    /// nothing named.
    pub fn retainTensor(self: *Self, id: TensorId) void {
        const t = self.getMut(id) catch return;
        t.program_refs += 1;
    }

    pub fn releaseTensor(self: *Self, id: TensorId) void {
        const t = self.getMut(id) catch return;
        if (t.program_refs > 0) t.program_refs -= 1;
        self.freeIfUnreferenced(id);
    }

    /// Count holders of a tensor the public API just created; its creator is the first.
    pub fn trackHolders(self: *Self, id: TensorId) void {
        const t = self.getMut(id) catch return;
        t.holders = 1;
    }

    pub fn holdTensor(self: *Self, id: TensorId) void {
        const t = self.getMut(id) catch return;
        if (t.holders) |*n| n.* += 1;
    }

    /// Give up one hold. A tensor nothing holds and no program reads loses its data;
    /// the id stays valid, as a folded weight's does.
    pub fn releaseHold(self: *Self, id: TensorId) void {
        const t = self.getMut(id) catch return;
        if (t.holders) |*n| if (n.* > 0) {
            n.* -= 1;
        };
        self.freeIfUnreferenced(id);
    }

    /// Nothing holds `id` and no program reads it. Only a counted tensor can be.
    pub fn tensorUnreferenced(self: *const Self, id: TensorId) bool {
        const t = self.getConst(id) catch return false;
        const holders = t.holders orelse return false;
        return holders == 0 and t.program_refs == 0;
    }

    fn freeIfUnreferenced(self: *Self, id: TensorId) void {
        if (!self.tensorUnreferenced(id)) return;
        self.releaseTensorData(id) catch {};
        // A derivation of it is now nobody's either (see `collectDerived`).
        if (self.derivedLocate(id) != null) self.collectDerived();
    }

    pub fn tensorProgramRefs(self: *const Self, id: TensorId) u32 {
        const t = self.getConst(id) catch return 0;
        return t.program_refs;
    }

    pub fn configureCache(self: *Self, cfg: CacheConfig) StorageError!void {
        if (self.cache) |*existing| existing.deinit();
        self.cache = cache_mod.Cache.init(self.allocator, cfg) catch |e| return mapCacheError(e);
    }

    pub fn hasCache(self: *const Self) bool {
        return self.cache != null;
    }

    pub fn registerSequenceCachePolicy(self: *Self, id: TensorId, policy: SequenceCachePolicy) StorageError!void {
        if (!self.ownsId(id)) return (self.ownerOf(id) orelse return StorageError.InvalidArgument).registerSequenceCachePolicy(id, policy);
        var cache_ptr: *Cache = if (self.cache) |*c| c else return StorageError.InvalidArgument;
        cache_ptr.registerTensorPolicy(self.localIndex(id), policy) catch |e| return mapCacheError(e);
    }

    /// Grow `id`'s axis `axis` to at least `min_size`, following its cache policy.
    /// Executed in `manager/grow.zig`.
    pub fn ensureTensorAxisCapacity(self: *Self, id: TensorId, axis: usize, min_size: usize) StorageError!void {
        const owner = self.ownerOf(id) orelse return StorageError.InvalidArgument;
        return grow.ensureTensorAxisCapacity(owner, id, axis, min_size);
    }

    /// Grow a rank-4 rolling cache and remap its retained logical rows from the
    /// old modulo to the new one. `logical_ends[b]` is the next write position.
    pub fn ensureRollingCacheCapacity(
        self: *Self,
        id: TensorId,
        min_size: usize,
        retained_history: usize,
        logical_ends: []const usize,
    ) StorageError!void {
        const owner = self.ownerOf(id) orelse return StorageError.InvalidArgument;
        return grow.ensureRollingCacheCapacity(owner, id, min_size, retained_history, logical_ends);
    }

    pub fn sequenceCachePolicy(self: *const Self, id: TensorId) SequenceCachePolicy {
        if (!self.ownsId(id)) return if (self.parent) |p| p.sequenceCachePolicy(id) else .{ .none = {} };
        if (self.cache) |*c| return c.tensorPolicy(self.localIndex(id));
        return .{ .none = {} };
    }

    pub fn sequenceCachePolicyInfo(self: *const Self, id: TensorId) SequenceCachePolicyInfo {
        if (!self.ownsId(id)) return if (self.parent) |p| p.sequenceCachePolicyInfo(id) else .{};
        if (self.cache) |*c| return c.tensorPolicyInfo(self.localIndex(id));
        return .{};
    }

    /// A host tensor: one flat, row-major buffer of `shape`.
    pub fn createTensor(self: *Self, dtype: DType, shape: []const usize, opts: Tensor.InitOptions) StorageError!TensorId {
        var t: *Tensor = self.allocator.create(Tensor) catch return StorageError.OutOfMemory;
        errdefer self.allocator.destroy(t);

        try t.init(self.allocator, dtype, shape, opts);
        errdefer t.deinit();

        return self.appendTensor(t);
    }

    fn appendTensor(self: *Self, t: *Tensor) StorageError!TensorId {
        const n = self.tensors.count();
        if (n >= IdRange.size) return StorageError.OutOfMemory;
        const id = self.range.base() + @as(TensorId, @intCast(n));
        _ = self.tensors.append(self.allocator, t) catch return StorageError.OutOfMemory;
        return id;
    }

    /// A host tensor whose bytes are `bytes` of `shared`, used in place (see
    /// `storage.SharedBytes`). The tensor holds a reference until its bytes are
    /// released or copied.
    pub fn createSharedTensor(self: *Self, dtype: DType, shape: []const usize, bytes: []const u8, shared: *storage_mod.SharedBytes, opts: Tensor.InitOptions) StorageError!TensorId {
        var t: *Tensor = self.allocator.create(Tensor) catch return StorageError.OutOfMemory;
        errdefer self.allocator.destroy(t);
        try t.initShared(self.allocator, dtype, shape, bytes, shared, opts);
        errdefer t.deinit();
        return self.appendTensor(t);
    }

    /// Create only a tensor's geometry. Compiler workspace values do not need
    /// physical bytes until liveness has assigned them to a slot.
    pub fn createTensorMetadata(self: *Self, dtype: DType, shape: []const usize, opts: Tensor.InitOptions) StorageError!TensorId {
        var no_bytes = opts;
        no_bytes.host_data = false;
        return self.createTensor(dtype, shape, no_bytes);
    }

    /// A tensor whose bytes live on `target` from the start: no host bytes are ever
    /// allocated for it. Its contents are undefined until written.
    pub fn createDeviceTensor(
        self: *Self,
        dtype: DType,
        shape: []const usize,
        opts: Tensor.InitOptions,
        target: DeviceRef,
    ) StorageError!TensorId {
        const d = self.deviceMemoryFor(target) orelse return StorageError.InvalidArgument;
        var device_opts = opts;
        device_opts.host_data = false;
        device_opts.chunk_rows = layout.chunkRows(dtype, shape, opts.quant_axis, d.maxBindingBytes());
        const id = try self.createTensor(dtype, shape, device_opts);
        try allocateDeviceChunks(self.allocator, try self.getMut(id), target, d, null);
        return id;
    }

    /// Give `id` new geometry in place, keeping the id (and so its place in every
    /// program naming it). Its bytes are dropped; `opts` says what it gets instead.
    pub fn reshapeTensor(self: *Self, id: TensorId, dtype: DType, shape: []const usize, opts: Tensor.InitOptions) StorageError!void {
        const t = try self.getMut(id);
        if (shape.len == 0 or shape.len > storage_mod.INLINE_RANK) return StorageError.InvalidArgument;
        var dims: [storage_mod.INLINE_RANK]usize = undefined;
        @memcpy(dims[0..shape.len], shape);
        const allocator = t.allocator;
        // Who holds the id is about the id, not its geometry.
        const holders = t.holders;
        const program_refs = t.program_refs;
        t.deinit();
        try t.init(allocator, dtype, dims[0..shape.len], opts);
        t.holders = holders;
        t.program_refs = program_refs;
    }

    /// Let `dst` read `src`'s host bytes in place until `releaseTensorData(dst)`.
    /// No reference is taken: the caller keeps `src` alive and unchanged meanwhile
    /// (a session does, for the length of one run, through its hold on what it
    /// bound). `dst` must have `src`'s byte length and no bytes of its own.
    pub fn lendHostBytes(self: *Self, dst_id: TensorId, src_id: TensorId) StorageError!void {
        const len = try (try self.getConst(src_id)).byteLen();
        const src = try self.backingConst(src_id);
        const dst = try self.getMut(dst_id);
        if (src.device.kind != .cpu or src.data.len < len) return StorageError.InvalidArgument;
        if (dst.backing_owner != null or dst.device.kind != .cpu or try dst.byteLen() != len) return StorageError.InvalidArgument;
        dst.releaseData();
        dst.data = @constCast(src.data[0..len]);
        dst.owns_data = false;
        dst.shared = null;
        dst.backing_bytes = len;
    }

    /// Make caller-owned `bytes` the host bytes of `id`, zero copy, until
    /// `releaseTensorData`: for memory valid only during a call, which whoever lent
    /// it takes back before returning. Never written through.
    pub fn lendExternalBytes(self: *Self, id: TensorId, bytes: []u8) StorageError!void {
        const dst = try self.getMut(id);
        if (dst.backing_owner != null or dst.device.kind != .cpu or try dst.byteLen() != bytes.len) return StorageError.InvalidArgument;
        dst.releaseData();
        dst.data = bytes;
        dst.owns_data = false;
        dst.shared = null;
        dst.backing_bytes = bytes.len;
    }

    /// Make `bytes` of `shared` the bytes of `id`, zero copy (see `Tensor.viewShared`).
    pub fn viewShared(self: *Self, id: TensorId, bytes: []const u8, shared: *SharedBytes) StorageError!void {
        return (try self.getMut(id)).viewShared(bytes, shared);
    }

    /// Move `src`'s bytes to `dst` without copying, where both have the same
    /// geometry and own their backing (no workspace alias). `src` keeps a buffer of
    /// the same capacity: `dst`'s old one when nothing else can see it, a fresh one
    /// otherwise. False, changing nothing, when the bytes cannot move; the caller
    /// copies instead. This is how a run's output leaves its frame: the frame keeps
    /// a buffer for the next run, and one an export of an earlier output still
    /// reads is never handed back to be written.
    pub fn moveBacking(self: *Self, dst_id: TensorId, src_id: TensorId) StorageError!bool {
        const dst = try self.getMut(dst_id);
        const src = try self.getMut(src_id);
        if (dst == src or dst.backing_owner != null or src.backing_owner != null) return false;
        if (src.dtype != dst.dtype or src.quant_axis != dst.quant_axis or src.chunk_rows != dst.chunk_rows or
            !std.mem.eql(usize, src.shape, dst.shape)) return false;
        const on_device = src.device.kind != .cpu;
        if (on_device and src.chunk_handles.len == 0) return false;
        if (!on_device and src.data.len == 0) return false;

        const dst_reusable = dst.device.eql(src.device) and dst.backing_bytes == src.backing_bytes and
            (if (on_device) dst.chunk_handles.len == src.chunk_handles.len else if (dst.shared) |sh| sh.soleHolder() else dst.owns_data and dst.data.len != 0);
        if (dst_reusable) {
            std.mem.swap([]u8, &dst.data, &src.data);
            std.mem.swap(bool, &dst.owns_data, &src.owns_data);
            std.mem.swap(?*SharedBytes, &dst.shared, &src.shared);
            std.mem.swap([]dm.DeviceHandle, &dst.chunk_handles, &src.chunk_handles);
            std.mem.swap(?dm.DeviceMemory, &dst.dev, &src.dev);
            return true;
        }

        // `src` needs a buffer of its own capacity before it gives its bytes away.
        var fresh: Tensor = src.*;
        if (on_device) {
            if (src.chunk_handles.len != 1) return false;
            const d = src.dev orelse return false;
            var caps = [_]usize{src.backing_bytes};
            fresh.chunk_handles = &.{};
            try allocateDeviceChunks(self.allocator, &fresh, src.device, d, &caps);
        } else {
            fresh.data = self.allocator.alignedAlloc(u8, std.mem.Alignment.fromByteUnits(64), src.backing_bytes) catch return StorageError.OutOfMemory;
            fresh.owns_data = true;
            fresh.shared = null;
        }
        dst.releaseData();
        dst.data = src.data;
        dst.owns_data = src.owns_data;
        dst.shared = src.shared;
        dst.device = src.device;
        dst.chunk_handles = src.chunk_handles;
        dst.dev = src.dev;
        dst.backing_bytes = src.backing_bytes;
        src.data = fresh.data;
        src.owns_data = fresh.owns_data;
        src.shared = fresh.shared;
        src.chunk_handles = fresh.chunk_handles;
        return true;
    }

    /// Give `id` the geometry of `like` and no bytes: what `moveBacking` and
    /// `copyTensorData` then fill.
    pub fn reshapeLike(self: *Self, id: TensorId, like: TensorId) StorageError!void {
        const l = try self.getConst(like);
        const t = try self.getConst(id);
        if (t.dtype == l.dtype and t.quant_axis == l.quant_axis and t.chunk_rows == l.chunk_rows and std.mem.eql(usize, t.shape, l.shape)) return;
        var dims: [storage_mod.INLINE_RANK]usize = undefined;
        @memcpy(dims[0..l.shape.len], l.shape);
        return self.reshapeTensor(id, l.dtype, dims[0..l.shape.len], .{ .quant_axis = l.quant_axis, .block_order = l.block_order, .host_data = false, .chunk_rows = l.chunk_rows });
    }

    /// Allocate device buffers for `id`, which has no bytes: split the way
    /// `target` takes it, contents undefined until written.
    pub fn allocateOnDevice(self: *Self, id: TensorId, target: DeviceRef) StorageError!void {
        const d = self.deviceMemoryFor(target) orelse return StorageError.InvalidArgument;
        const t = try self.getMut(id);
        if (t.data.len != 0 or t.chunk_handles.len != 0 or t.backing_owner != null) return StorageError.InvalidArgument;
        const rows = layout.chunkRows(t.dtype, t.shape, t.quant_axis, d.maxBindingBytes());
        if (rows != t.chunk_rows) {
            var dims: [storage_mod.INLINE_RANK]usize = undefined;
            @memcpy(dims[0..t.shape.len], t.shape);
            try self.reshapeTensor(id, t.dtype, dims[0..t.shape.len], .{ .quant_axis = t.quant_axis, .block_order = t.block_order, .host_data = false, .chunk_rows = rows });
        }
        try allocateDeviceChunks(self.allocator, try self.getMut(id), target, d, null);
    }

    pub fn getConst(self: *const Self, id: TensorId) StorageError!*const Tensor {
        if (IdRange.of(id) != self.range) return (self.parent orelse return StorageError.InvalidArgument).getConst(id);
        const idx: usize = id - self.range.base();
        if (idx >= self.tensors.count()) return StorageError.InvalidArgument;
        return self.tensors.get(idx);
    }

    pub fn getMut(self: *Self, id: TensorId) StorageError!*Tensor {
        if (IdRange.of(id) != self.range) return (self.parent orelse return StorageError.InvalidArgument).getMut(id);
        const idx: usize = id - self.range.base();
        if (idx >= self.tensors.count()) return StorageError.InvalidArgument;
        return self.tensors.get(idx);
    }

    fn backingId(self: *const Self, id: TensorId) StorageError!TensorId {
        var cur = id;
        var depth: usize = 0;
        while (true) : (depth += 1) {
            if (depth > 1) return StorageError.InvalidArgument;
            const t = try self.getConst(cur);
            cur = t.backing_owner orelse return cur;
        }
    }

    pub fn physicalBackingId(self: *const Self, id: TensorId) StorageError!TensorId {
        return self.backingId(id);
    }

    pub fn markWorkspaceTensor(self: *Self, id: TensorId) StorageError!void {
        (try self.getMut(id)).workspace_owned = true;
    }

    pub fn tensorIsWorkspace(self: *const Self, id: TensorId) StorageError!bool {
        return (try self.getConst(id)).workspace_owned;
    }

    /// The tensor holding `id`'s bytes: itself, or the workspace slot it aliases.
    /// Public for `manager/store_view.zig`, which resolves every tensor through it.
    pub fn backingConst(self: *const Self, id: TensorId) StorageError!*const Tensor {
        return self.getConst(try self.backingId(id));
    }

    pub fn backingMut(self: *Self, id: TensorId) StorageError!*Tensor {
        return self.getMut(try self.backingId(id));
    }

    /// The host bytes `id` reads (its backing's, for a workspace alias) and a
    /// reference that keeps them valid whatever later happens to the tensor, which
    /// the caller releases. See `Tensor.shareBytes`.
    pub fn shareHostBytes(self: *Self, id: TensorId) StorageError!struct { shared: *storage_mod.SharedBytes, bytes: []const u8 } {
        const len = try (try self.getConst(id)).byteLen();
        const t = try self.backingMut(id);
        const shared = try t.shareBytes();
        if (t.data.len < len) {
            shared.release();
            return StorageError.InvalidArgument;
        }
        return .{ .shared = shared, .bytes = t.data[0..len] };
    }

    /// Make `id` a logical view of `owner`'s physical workspace allocation.
    /// Aliases are deliberately one level deep and never own backing bytes.
    pub fn aliasTensorBacking(self: *Self, id: TensorId, owner: TensorId) StorageError!void {
        if (id == owner) return;
        const canonical = try self.backingId(owner);
        if (canonical != owner) return StorageError.InvalidArgument;
        const t = try self.getMut(id);
        t.releaseData();
        t.backing_owner = owner;
    }

    /// Grow a canonical host backing to the capacity chosen by workspace
    /// planning. Contents are intentionally discarded: reusable workspace
    /// lifetimes must begin with a full write.
    pub fn reserveHostBacking(self: *Self, id: TensorId, bytes: usize) StorageError!void {
        const t = try self.getMut(id);
        if (t.backing_owner != null or t.device.kind != .cpu) return StorageError.InvalidArgument;
        if (t.data.len >= bytes) {
            t.backing_bytes = t.data.len;
            return;
        }
        t.dropHostBytes();
        t.data = self.allocator.alignedAlloc(u8, std.mem.Alignment.fromByteUnits(64), bytes) catch return StorageError.OutOfMemory;
        @memset(t.data, 0);
        t.owns_data = true;
        t.backing_bytes = bytes;
    }

    /// Free a tensor's backing buffer (keeping metadata) to reclaim memory once it
    /// is provably unused by the compiled program — e.g. a weight an optimization
    /// pass has derived away. The id stays valid for shape/dtype validation;
    /// executing against the tensor afterward is a bug. Idempotent.
    pub fn releaseTensorData(self: *Self, id: TensorId) StorageError!void {
        const t: *Tensor = try self.getMut(id);
        t.releaseData();
    }

    /// Bytes in the tensor's physical backing. This is the resource used for
    /// specialization-cache budgeting.
    pub fn tensorBackingBytes(self: *const Self, id: TensorId) StorageError!usize {
        const t = try self.getConst(id);
        if (t.backing_owner != null) return 0;
        return t.backing_bytes;
    }

    /// Bytes of this tensor's packed layout, independent of whether it currently
    /// owns or aliases a physical backing.
    pub fn tensorLogicalBackingBytes(self: *const Self, id: TensorId) StorageError!usize {
        return (try self.getConst(id)).byteLen();
    }

    pub fn tensorHasBacking(self: *const Self, id: TensorId) StorageError!bool {
        const t = try self.backingConst(id);
        return if (t.device.kind == .cpu) t.data.len != 0 else t.chunk_handles.len != 0;
    }

    pub fn writeFromPackedScalar(self: *Self, id: TensorId, packed_bytes: []const u8) StorageError!void {
        if (!(try self.tensorHasBacking(id))) try self.reserveHostBacking(id, try self.tensorLogicalBackingBytes(id));
        var t: *Tensor = try self.getMut(id);
        return t.writeFromPackedScalar(packed_bytes);
    }

    pub fn readToPackedScalar(self: *const Self, id: TensorId, out: []u8) StorageError!void {
        const t: *const Tensor = try self.getConst(id);
        return t.readToPackedScalar(out);
    }

    pub fn writeFromPackedQuant(self: *Self, id: TensorId, packed_bytes: []const u8) StorageError!void {
        if (!(try self.tensorHasBacking(id))) try self.reserveHostBacking(id, try self.tensorLogicalBackingBytes(id));
        var t: *Tensor = try self.getMut(id);
        return t.writeFromPackedQuant(packed_bytes);
    }

    /// Read a range of `id`'s packed quant blocks (see `Tensor.readQuantBlocks`).
    pub fn readQuantBlocks(self: *const Self, id: TensorId, first_block: usize, out: []u8) StorageError!void {
        const t: *const Tensor = try self.getConst(id);
        return t.readQuantBlocks(first_block, out);
    }

    /// Write a range of `id`'s row-major elements (see `Tensor.writeScalarRange`).
    pub fn writeScalarRange(self: *Self, id: TensorId, first_elem: usize, packed_bytes: []const u8) StorageError!void {
        if (!(try self.tensorHasBacking(id))) try self.reserveHostBacking(id, try self.tensorLogicalBackingBytes(id));
        const t: *Tensor = try self.getMut(id);
        return t.writeScalarRange(first_elem, packed_bytes);
    }

    /// Read a range of `id`'s row-major elements (see `Tensor.readScalarRange`).
    pub fn readScalarRange(self: *const Self, id: TensorId, first_elem: usize, out: []u8) StorageError!void {
        const t: *const Tensor = try self.getConst(id);
        return t.readScalarRange(first_elem, out);
    }

    pub fn readToPackedQuant(self: *const Self, id: TensorId, out: []u8) StorageError!void {
        const t: *const Tensor = try self.getConst(id);
        return t.readToPackedQuant(out);
    }

    /// Read `id` into the device-independent packed layout wherever it lives,
    /// staging D2H when it is device-resident. The `readToPacked*`/
    /// `writeFromPacked*` pair above stays host-only on purpose: they back
    /// `Tensor.read`/`write`, which read and write the host tensors callers hold.
    /// This pair is for internals that must reach a value at its actual
    /// placement — weight write-through being the motivating case.
    ///
    /// "Wherever it lives" includes inside a derived weight: a weight a pass folded away
    /// keeps its metadata and loses its bytes, and a read of it has to find them anyway.
    /// The write direction is deliberately NOT symmetric — a write has to reach every
    /// copy, which is `writeDerivedSource`, not one buffer.
    pub fn readPackedAtPlacement(self: *Self, id: TensorId, out: []u8) StorageError!void {
        if (!try self.tensorHasBacking(id)) {
            if (self.derivedLocate(id)) |at| return fold.readDerivedPacked(self, at, out);
        }
        const t: *const Tensor = try self.getConst(id);
        return self.readBytesAtPlacement(t, 0, out[0..try t.byteLen()]);
    }

    /// Write device-independent packed bytes into `id` at its actual placement,
    /// staging H2D when it is device-resident. See `readPackedAtPlacement`.
    pub fn writePackedAtPlacement(self: *Self, id: TensorId, packed_bytes: []const u8) StorageError!void {
        const t: *Tensor = try self.getMut(id);
        const len = try t.byteLen();
        if (packed_bytes.len < len) return StorageError.InvalidArgument;
        return writeBytesAtPlacement(t, 0, packed_bytes[0..len]);
    }

    /// Read packed quant blocks `[first_block, ..)` of `id` into `out`, wherever it lives.
    pub fn readQuantBlocksAtPlacement(self: *Self, id: TensorId, first_block: usize, out: []u8) StorageError!void {
        const t: *const Tensor = try self.getConst(id);
        return self.readBytesAtPlacement(t, first_block * t.dtype.info().block_bytes, out);
    }

    /// Write `bytes` at byte `offset` of `id`'s packed layout, wherever it lives: a
    /// copy into the host buffer, or an upload into the device chunks it spans.
    pub fn writeAtPlacement(self: *Self, id: TensorId, offset: usize, bytes: []const u8) StorageError!void {
        return writeBytesAtPlacement(try self.getMut(id), offset, bytes);
    }

    /// Bytes `[offset, offset + out.len)` of `t`'s packed layout. On a device each
    /// spanned chunk is one region of a single batched readback.
    fn readBytesAtPlacement(self: *Self, t: *const Tensor, offset: usize, out: []u8) StorageError!void {
        const total = try t.byteLen();
        if (offset + out.len > total) return StorageError.InvalidArgument;
        if (t.device.kind == .cpu) {
            if (t.data.len < total) return StorageError.InvalidArgument;
            @memcpy(out, t.data[offset..][0..out.len]);
            return;
        }
        const d = t.dev orelse return StorageError.InvalidArgument;
        var regions: std.ArrayList(dm.D2HRegion) = .empty;
        defer regions.deinit(self.allocator);
        for (t.chunk_handles, 0..) |h, i| {
            const c = t.chunk(i);
            const lo = @max(offset, c.offset);
            const hi = @min(offset + out.len, c.offset + c.len);
            if (lo < hi) regions.append(self.allocator, .{ .dst = out[lo - offset .. hi - offset], .handle = h, .src_offset = lo - c.offset }) catch return StorageError.OutOfMemory;
        }
        d.copyD2HMany(regions.items) catch return StorageError.InvalidArgument;
    }

    fn writeBytesAtPlacement(t: *Tensor, offset: usize, bytes: []const u8) StorageError!void {
        const total = try t.byteLen();
        if (offset + bytes.len > total) return StorageError.InvalidArgument;
        if (t.device.kind == .cpu) {
            try t.ensureWritable();
            if (t.data.len < total) return StorageError.InvalidArgument;
            @memcpy(t.data[offset..][0..bytes.len], bytes);
            return;
        }
        const d = t.dev orelse return StorageError.InvalidArgument;
        for (t.chunk_handles, 0..) |h, i| {
            const c = t.chunk(i);
            const lo = @max(offset, c.offset);
            const hi = @min(offset + bytes.len, c.offset + c.len);
            if (lo < hi) d.copyH2D(h, lo - c.offset, bytes[lo - offset .. hi - offset]) catch return StorageError.InvalidArgument;
        }
    }

    // --- Device registry + migration (move semantics) ---

    /// Install the device registry used by `moveTensor` / `Tensor.to`. `gpu_entries`
    /// is borrowed (the caller — a `Context` — owns the backing for its lifetime).
    pub fn setDeviceRegistry(self: *Self, gpu_entries: []const DeviceEntry) void {
        self.device_registry = gpu_entries;
    }

    /// The `DeviceMemory` for `ref`, or null for cpu / an unregistered index.
    pub fn deviceMemoryFor(self: *const Self, ref: DeviceRef) ?dm.DeviceMemory {
        if (ref.kind == .cpu) return null;
        if (ref.index >= self.device_registry.len) return null;
        return self.device_registry[ref.index].mem;
    }

    /// Which device a tensor's bytes currently live on.
    pub fn tensorDevice(self: *const Self, id: TensorId) StorageError!DeviceRef {
        const t: *const Tensor = try self.backingConst(id);
        return t.device;
    }

    /// Copy `src_id`'s logical contents into `dst_id`, honoring each tensor's
    /// residency (any host/device combination): the source's packed bytes are read
    /// (D2H when it is on a device) and written into the destination (H2D when it
    /// is). dtype and logical shape must match. Used to seed a device-resident
    /// recurrent state slot from a caller's host tensor, to carry recurrent state
    /// from a run's output into its slot, and to mirror device state back to a host
    /// tensor for reads.
    pub fn copyTensorData(self: *Self, dst_id: TensorId, src_id: TensorId) StorageError!void {
        const logical: *const Tensor = try self.getConst(src_id);
        const dst: *Tensor = try self.getMut(dst_id);
        if (logical.dtype != dst.dtype or !std.mem.eql(usize, logical.shape, dst.shape)) return StorageError.InvalidArgument;
        if (dst.backing_owner != null) return StorageError.InvalidArgument;
        // A workspace alias reads its owner's bytes, a prefix of them.
        const src: *const Tensor = try self.backingConst(src_id);

        const len: usize = try logical.byteLen();
        if (src.device.kind == .cpu) return writeBytesAtPlacement(dst, 0, src.data[0..len]);
        if (try copyOnDevice(dst, src, len)) return;
        const buf: []u8 = self.allocator.alloc(u8, len) catch return StorageError.OutOfMemory;
        defer self.allocator.free(buf);
        try self.readBytesAtPlacement(src, 0, buf);
        try writeBytesAtPlacement(dst, 0, buf);
    }

    /// Copy between two single-buffer tensors on the same device, buffer to buffer.
    /// The copy is queued behind whatever wrote `src`, so nothing waits on the
    /// device. False when the layout needs the host path: another device, several
    /// chunks, or a length that is not whole 4-byte words.
    fn copyOnDevice(dst: *Tensor, src: *const Tensor, len: usize) StorageError!bool {
        if (!dst.device.eql(src.device) or len % 4 != 0) return false;
        if (src.chunk_handles.len != 1 or dst.chunk_handles.len != 1) return false;
        const d = src.dev orelse return false;
        d.copyD2D(dst.chunk_handles[0], 0, src.chunk_handles[0], 0, len) catch return StorageError.InvalidArgument;
        return true;
    }

    /// Zero a tensor's contents at its current placement: host bytes are cleared
    /// directly; a device tensor gets zero bytes uploaded into each chunk buffer.
    /// Used by `Model.resetState` so recurrent state clears correctly whether it
    /// lives on the host or exclusively on a device.
    pub fn zeroTensorData(self: *Self, id: TensorId) StorageError!void {
        const t: *Tensor = try self.getMut(id);
        if (t.device.kind == .cpu) {
            try t.ensureWritable();
            @memset(t.data, 0);
            return;
        }
        const d = t.dev orelse return StorageError.InvalidArgument;
        for (t.chunk_handles, 0..) |h, i| try grow.zeroDeviceRange(self, d, h, 0, t.chunk(i).len);
    }

    /// Materialize one compiler-planned workspace slot directly at its final
    /// placement: one buffer of `bytes`, which every member aliases. Compile-time
    /// contents are uploaded only for synthetic values that actually own initialized
    /// host bytes.
    pub fn materializeWorkspaceSlot(
        self: *Self,
        owner_id: TensorId,
        target: DeviceRef,
        dev: ?dm.DeviceMemory,
        bytes: usize,
        preserve_contents: bool,
    ) StorageError!void {
        const owner = try self.getMut(owner_id);
        if (owner.backing_owner != null) return StorageError.InvalidArgument;
        if (target.kind == .cpu) {
            try self.reserveHostBacking(owner_id, bytes);
            return;
        }
        if (owner.device.eql(target) and owner.chunk_handles.len == 1) return;
        if (preserve_contents) {
            return self.moveTensor(owner_id, target, dev);
        }

        owner.releaseData();
        const d = dev orelse return StorageError.InvalidArgument;
        return allocateDeviceChunks(self.allocator, owner, target, d, &.{bytes});
    }

    /// Give `t`, which holds no bytes, fresh device buffers on `target`: one per chunk,
    /// of `capacities` bytes each (null: exactly each chunk's length).
    fn allocateDeviceChunks(allocator: std.mem.Allocator, t: *Tensor, target: DeviceRef, d: dm.DeviceMemory, capacities: ?[]const usize) StorageError!void {
        const n = t.chunkCount();
        if (capacities) |caps| if (caps.len != n) return StorageError.InvalidArgument;
        const handles = allocator.alloc(dm.DeviceHandle, n) catch return StorageError.OutOfMemory;
        var allocated: usize = 0;
        errdefer {
            for (handles[0..allocated]) |h| d.free(h);
            allocator.free(handles);
        }
        var total: usize = 0;
        while (allocated < n) : (allocated += 1) {
            const cap = if (capacities) |caps| caps[allocated] else t.chunk(allocated).len;
            handles[allocated] = d.alloc(cap, 64) catch return StorageError.OutOfMemory;
            total = std.math.add(usize, total, cap) catch return StorageError.InvalidArgument;
        }
        t.device = target;
        t.chunk_handles = handles;
        t.dev = d;
        t.owns_data = false;
        t.backing_bytes = total;
    }

    /// Migrate a tensor to `target` (move semantics: the source-device copy is freed),
    /// split the way that device takes it (`storage/layout.zig`). `dev` must be the
    /// target device's `DeviceMemory` when `target.kind != .cpu`. The tensor id,
    /// logical shape and bookkeeping are preserved. Every chunk is a run of the packed
    /// layout, so a move is one copy per chunk with no re-arrangement.
    pub fn moveTensor(self: *Self, id: TensorId, target: DeviceRef, dev: ?dm.DeviceMemory) StorageError!void {
        const t: *Tensor = try self.getMut(id);
        if (t.device.eql(target)) return; // idempotent
        const len: usize = try t.byteLen();

        // The packed bytes on the host: `t`'s own buffer, or a D2H of its chunks.
        var staged: ?[]align(64) u8 = null;
        errdefer if (staged) |b| self.allocator.free(b);
        const host: []const u8 = if (t.device.kind == .cpu) blk: {
            const b = self.backingConst(id) catch return StorageError.InvalidArgument;
            if (b.data.len < len) return StorageError.InvalidArgument;
            break :blk b.data[0..len];
        } else blk: {
            const b = self.allocator.alignedAlloc(u8, std.mem.Alignment.fromByteUnits(64), len) catch return StorageError.OutOfMemory;
            staged = b;
            try self.readBytesAtPlacement(t, 0, b);
            break :blk b;
        };

        if (target.kind == .cpu) {
            // Device -> host: the staged buffer becomes the tensor's bytes.
            t.releaseData();
            t.data = staged.?;
            staged = null;
            t.owns_data = true;
            t.backing_bytes = len;
            t.chunk_rows = t.shape[0];
            return;
        }

        const d = dev orelse return StorageError.InvalidArgument;
        var moved = t.*;
        moved.chunk_rows = layout.chunkRows(t.dtype, t.shape, t.quant_axis, d.maxBindingBytes());
        moved.chunk_handles = &.{};
        moved.dev = null;
        moved.data = &.{};
        try allocateDeviceChunks(self.allocator, &moved, target, d, null);
        errdefer {
            for (moved.chunk_handles) |h| d.free(h);
            self.allocator.free(moved.chunk_handles);
        }
        for (moved.chunk_handles, 0..) |h, i| {
            const c = moved.chunk(i);
            d.copyH2D(h, 0, host[c.offset..][0..c.len]) catch return StorageError.InvalidArgument;
        }
        // The old placement (host bytes or another device's chunks) is freed only now
        // that every byte has landed.
        if (staged) |b| self.allocator.free(b);
        staged = null;
        t.releaseData();
        t.chunk_rows = moved.chunk_rows;
        t.device = moved.device;
        t.chunk_handles = moved.chunk_handles;
        t.dev = moved.dev;
        t.owns_data = false;
        t.backing_bytes = moved.backing_bytes;
    }

    /// The store as the runtime's `TensorStore` interface — how an executor reaches
    /// tensors without depending on this layer (see `manager/store_view.zig`).
    pub fn tensorStore(self: *Self) tensor_store.TensorStore {
        return store_view.of(self);
    }
};

// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");
const builtin = @import("builtin");

const types = @import("../backend/types.zig");
const utils = @import("../backend/utils.zig");
const small_vec = @import("../small_vec.zig");
// Device-memory vtable + handle type. This module is std-only (no wgpu), so
// importing it keeps `storage.zig` GPU-API-agnostic and introduces no import
// cycle: the dependency edge is storage -> runtime/device_memory -> std.
const dm = @import("../runtime/device_memory.zig");

const SmallVec = small_vec.SmallVec;
pub const INLINE_RANK: usize = 8;

pub const DType = types.DType;

/// Errors for in-memory storage.
///
/// This module is intentionally backend-agnostic.
pub const StorageError = error{
    InvalidArgument,
    OutOfMemory,
};

/// Which device a tensor's bytes currently live on. Move semantics: a tensor is
/// resident on exactly one device at a time. `.gpu` uses `index` to name which GPU
/// in the Context's device registry (multi-GPU); `.cpu` ignores `index`.
pub const DeviceRef = bitpack struct(u16) {
    kind: enum(u8) { cpu = 0, gpu = 1 } = .cpu,
    index: u8 = 0,

    pub fn isCpu(self: DeviceRef) bool {
        return self.kind == .cpu;
    }
    pub fn eql(a: DeviceRef, b: DeviceRef) bool {
        return a.kind == b.kind and a.index == b.index;
    }
};

/// Read-only bytes several holders share, freed when the last lets go: a file
/// mapping, a heap buffer a tensor handed over, or another library's memory (a
/// DLPack import), handed back through its own release.
///
/// A loaded model's weights are its mapped `.aion` payloads, used in place: the
/// in-memory layout is the file layout, so a weight needs no allocation and no
/// copy, and its pages are the page cache's to drop and fault back. A tensor
/// exported to another library (DLPack) shares its buffer the same way, so the
/// export stays valid whatever later happens to the tensor. Shared bytes are never
/// written: a tensor about to be written takes them back if it is the only holder
/// of a heap buffer, and a private copy otherwise (`Tensor.ensureWritable`).
pub const SharedBytes = struct {
    gpa: std.mem.Allocator,
    source: union(enum) {
        map: std.Io.File.MemoryMap,
        heap: []align(64) u8,
        /// Memory someone else owns; `release(ctx)` hands it back.
        external: struct { ctx: ?*anyopaque, release: Release },
    },
    refs: std.atomic.Value(usize),

    /// Hands memory back to its owner. Callable from C, so a host passes its own.
    pub const Release = *const fn (ctx: ?*anyopaque) callconv(.c) void;

    /// Take `map` over, holding one reference for the caller.
    pub fn adoptMap(gpa: std.mem.Allocator, map: std.Io.File.MemoryMap) StorageError!*SharedBytes {
        return create(gpa, .{ .map = map });
    }

    /// Take `heap` (allocated by `gpa`) over, holding one reference for the caller.
    pub fn adoptHeap(gpa: std.mem.Allocator, heap: []align(64) u8) StorageError!*SharedBytes {
        return create(gpa, .{ .heap = heap });
    }

    /// Take memory someone else owns over, holding one reference for the caller:
    /// `release(ctx)` runs once the last holder lets go.
    pub fn adoptExternal(gpa: std.mem.Allocator, ctx: ?*anyopaque, release_fn: Release) StorageError!*SharedBytes {
        return create(gpa, .{ .external = .{ .ctx = ctx, .release = release_fn } });
    }

    /// Free a wrapper nothing else holds without releasing what it wraps: for a
    /// caller whose ownership of the source did not, in the end, transfer.
    pub fn abandon(self: *SharedBytes) void {
        std.debug.assert(self.refs.load(.acquire) == 1);
        self.gpa.destroy(self);
    }

    fn create(gpa: std.mem.Allocator, source: @FieldType(SharedBytes, "source")) StorageError!*SharedBytes {
        const self = gpa.create(SharedBytes) catch return StorageError.OutOfMemory;
        self.* = .{ .gpa = gpa, .source = source, .refs = .init(1) };
        return self;
    }

    pub fn retain(self: *SharedBytes) void {
        _ = self.refs.fetchAdd(1, .monotonic);
    }

    /// Whether the caller's reference is the only one: nothing else can see a write.
    pub fn soleHolder(self: *const SharedBytes) bool {
        return self.refs.load(.acquire) == 1;
    }

    pub fn release(self: *SharedBytes) void {
        if (self.refs.fetchSub(1, .acq_rel) != 1) return;
        switch (self.source) {
            .map => |*map| {
                var io_backend: std.Io.Threaded = .init_single_threaded;
                io_backend.allocator = self.gpa;
                map.destroy(io_backend.io());
            },
            .heap => |heap| self.gpa.free(heap),
            .external => |e| e.release(e.ctx),
        }
        self.gpa.destroy(self);
    }

    /// Give back the pages wholly inside `bytes` of a file mapping, which a holder is
    /// letting go of, so a weight re-laid into a copy is not resident twice. They are
    /// clean file pages, so this loses nothing; anything that reads them again (another
    /// holder of the same range, an export) faults them back in from the file. macOS
    /// takes it as a hint: the pages stay resident until it runs short of memory (what
    /// drops them there, `msync` invalidation, also empties the file cache). A no-op for
    /// other sources: a heap buffer is freed with its last holder, and memory someone
    /// else owns is theirs to manage.
    fn discard(self: *const SharedBytes, bytes: []const u8) void {
        if (self.source != .map) return;
        const page = std.heap.pageSize();
        const start = std.mem.alignForward(usize, @intFromPtr(bytes.ptr), page);
        const end = std.mem.alignBackward(usize, @intFromPtr(bytes.ptr) + bytes.len, page);
        if (end <= start) return;
        const pages: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(start);
        switch (builtin.os.tag) {
            // Unlocking pages that were never locked removes them from the working set
            // (and reports ERROR_NOT_LOCKED, which is the expected outcome here).
            .windows => _ = VirtualUnlock(pages, end - start),
            .linux, .macos, .ios, .freebsd, .netbsd, .openbsd => std.posix.madvise(pages, end - start, std.posix.MADV.DONTNEED) catch {},
            else => {},
        }
    }

    extern "kernel32" fn VirtualUnlock(address: *anyopaque, size: usize) callconv(.winapi) std.os.windows.BOOL;

    /// The heap buffer back, when `bytes` is all of it and the caller holds the only
    /// reference; this is then gone. Null for a mapping, a part of a buffer, or one
    /// someone else still holds.
    fn reclaim(self: *SharedBytes, bytes: []const u8) ?[]align(64) u8 {
        const heap = switch (self.source) {
            .heap => |h| h,
            .map, .external => return null,
        };
        if (heap.ptr != bytes.ptr or heap.len != bytes.len) return null;
        if (self.refs.load(.acquire) != 1) return null;
        self.gpa.destroy(self);
        return heap;
    }
};

/// The alignment shared bytes of `dtype` need: an element's (all a kernel relies
/// on), and 64 bytes for quantized blocks, which only a file lays out.
fn sharedAlignment(dtype: DType) usize {
    const info = dtype.info();
    return if (info.is_quantized) 64 else info.block_bytes;
}

/// Byte range of one dim-0 chunk inside the packed layout.
pub const Chunk = struct { offset: usize, len: usize, rows: usize };

/// A tensor: one row-major buffer.
///
/// Quantized layout: a quantized tensor has one *block axis* (`quant_axis`); along
/// it every `block_elems` consecutive elements form one `block_bytes` block, the last
/// one filled up with zeros when the axis ends inside it, and the bytes are row-major
/// over the block-space shape (the shape with `shape[quant_axis]` counted in blocks) —
/// exactly the `.aion` file layout.
///   - `quant_axis = rank-2` for matmul-B weights `[..., K, N]` → blocks along K.
///   - `quant_axis = last` for embedding tables `[V, D]` → one row of the table is a
///     contiguous run of blocks.
///
/// On a device the bytes may be split along dim 0 into chunks of `chunk_rows` rows,
/// each its own device buffer (`storage/layout.zig` says when). Every chunk is a
/// contiguous run of the packed layout, so a chunked tensor needs no translation to
/// or from the host: chunk `i` is bytes `chunk(i).offset ..` of the packed buffer.
pub const Tensor = struct {
    allocator: std.mem.Allocator,

    dtype: DType,
    rank: u8,
    /// Block axis for quantized tensors. Ignored for scalar dtypes.
    quant_axis: u8 = 0,
    /// Block order of a quantized weight. In-memory only: a layout pass sets it on
    /// the weight it derives, and nothing writes it to a package.
    block_order: types.QuantBlockOrder = .row_major,
    shape: []const usize,
    shape_storage: SmallVec(usize, INLINE_RANK),
    /// Bytes of the packed layout (row-major; block space for quant). Kept with
    /// `shape`, because every step asks it of every operand.
    byte_len: usize = 0,
    /// Rows of dim 0 in each device chunk: `shape[0]` for a tensor in one buffer,
    /// which is every host tensor.
    chunk_rows: usize,

    /// Host bytes (packed layout). Empty on a device or when released. Owned bytes
    /// are a 64-byte-aligned allocation (`ownedBytes`); shared ones are aligned to
    /// their element, which is all a kernel relies on.
    data: []u8,
    owns_data: bool = true,
    /// The shared bytes `data` is a view of, for a tensor borrowing its bytes; `data`
    /// is then read-only (see `ensureWritable`).
    shared: ?*SharedBytes = null,

    // --- Device residency (move semantics) ---
    // A tensor lives on exactly one device. On `.cpu`, bytes are in `data` and
    // `chunk_handles` is empty. On a `.gpu` device (after `StorageManager.moveTensor`),
    // `data` is freed and the bytes live in per-chunk device buffers named by
    // `chunk_handles`, allocated from `dev`.
    // Disambiguation: `data.len == 0 && device.kind == .cpu` means released/dead;
    // `data.len == 0 && device.kind == .gpu` means live on the device.
    device: DeviceRef = .{},
    /// Owned: freed (and each handle released via `dev`) in `deinit`.
    chunk_handles: []dm.DeviceHandle = &[_]dm.DeviceHandle{},
    /// Borrowed (non-owning) device-memory interface for `chunk_handles`.
    dev: ?dm.DeviceMemory = null,
    /// Workspace-only physical alias. Logical layout remains on this tensor;
    /// bytes and device handles are resolved through the canonical owner.
    backing_owner: ?u32 = null,
    /// Bytes reserved by this canonical physical backing.
    backing_bytes: usize = 0,
    workspace_owned: bool = false,
    /// Live compiled programs naming this tensor. Maintained by
    /// `StorageManager.retainTensor`/`releaseTensor`; see those for why the count
    /// lives on the tensor rather than in the model that compiled the program.
    program_refs: u32 = 0,
    /// Holders outside compiled programs — API handles, a builder binding it, a model
    /// with it bound as an input — of a tensor the public API created. Null for one a
    /// model or a pass made, which its maker frees.
    holders: ?u32 = null,

    const Self = @This();

    pub const InitOptions = struct {
        /// Block axis for quantized tensors. Ignored for scalar dtypes.
        /// Must be < rank when the dtype is quantized.
        quant_axis: u8 = 0,
        block_order: types.QuantBlockOrder = .row_major,
        /// Allocate zeroed host bytes. Off, the tensor starts without backing, for one
        /// whose bytes live elsewhere — a workspace slot, or chunks on a device.
        host_data: bool = true,
        /// Rows of dim 0 per device chunk; null keeps the tensor in one buffer.
        chunk_rows: ?usize = null,
        /// Zero the host bytes. Off for a tensor its creator overwrites whole, where
        /// the fill is a full extra pass over memory that is thrown away.
        zero_fill: bool = true,
    };

    pub fn init(self: *Self, allocator: std.mem.Allocator, dtype: DType, shape_in: []const usize, opts: InitOptions) StorageError!void {
        if (shape_in.len == 0 or shape_in.len > INLINE_RANK) return StorageError.InvalidArgument;
        for (shape_in) |d| if (d == 0) return StorageError.InvalidArgument;
        const di = dtype.info();
        if (di.is_quantized and opts.quant_axis >= shape_in.len) return StorageError.InvalidArgument;
        const chunk_rows = opts.chunk_rows orelse shape_in[0];
        if (chunk_rows == 0 or chunk_rows > shape_in[0]) return StorageError.InvalidArgument;
        // A chunk boundary must fall on a whole block when dim 0 is the block axis.
        if (di.is_quantized and opts.quant_axis == 0 and chunk_rows % di.block_elems != 0 and chunk_rows != shape_in[0]) return StorageError.InvalidArgument;

        const shape_storage = SmallVec(usize, INLINE_RANK).initFromSlice(allocator, shape_in) catch return StorageError.OutOfMemory;
        self.* = .{
            .allocator = allocator,
            .dtype = dtype,
            .rank = @intCast(shape_in.len),
            .quant_axis = opts.quant_axis,
            .block_order = opts.block_order,
            .shape = &[_]usize{},
            .shape_storage = shape_storage,
            .chunk_rows = chunk_rows,
            .data = &[_]u8{},
        };
        self.shape = self.shape_storage.constSlice();
        errdefer self.deinit();

        self.byte_len = try self.rowsByteLen(self.shape[0]);
        if (!opts.host_data) return;
        // Allocate backing buffer aligned for SIMD-friendly accesses.
        const data: []align(64) u8 = allocator.alignedAlloc(u8, std.mem.Alignment.fromByteUnits(64), self.byte_len) catch return StorageError.OutOfMemory;
        if (opts.zero_fill) @memset(data, 0);
        self.data = data;
        self.backing_bytes = data.len;
    }

    /// A host tensor whose bytes are `bytes` of `shared`, used in place. `bytes`
    /// must be the tensor's exact packed length, aligned to its element (a
    /// quantized dtype's blocks: 64 bytes, as a file lays them out).
    pub fn initShared(self: *Self, allocator: std.mem.Allocator, dtype: DType, shape_in: []const usize, bytes: []const u8, shared: *SharedBytes, opts: InitOptions) StorageError!void {
        var no_bytes = opts;
        no_bytes.host_data = false;
        no_bytes.chunk_rows = null;
        try self.init(allocator, dtype, shape_in, no_bytes);
        errdefer self.deinit();
        if (bytes.len != self.byte_len or !std.mem.isAligned(@intFromPtr(bytes.ptr), sharedAlignment(dtype))) return StorageError.InvalidArgument;
        self.data = @constCast(bytes);
        self.owns_data = false;
        self.backing_bytes = bytes.len;
        self.shared = shared;
        shared.retain();
    }

    /// Make `bytes` of `shared` this tensor's bytes, in place of whatever it held:
    /// geometry unchanged, zero copy. Same contract as `initShared`.
    pub fn viewShared(self: *Self, bytes: []const u8, shared: *SharedBytes) StorageError!void {
        if (self.backing_owner != null) return StorageError.InvalidArgument;
        if (bytes.len != self.byte_len or !std.mem.isAligned(@intFromPtr(bytes.ptr), sharedAlignment(self.dtype))) return StorageError.InvalidArgument;
        shared.retain();
        self.releaseData();
        self.data = @constCast(bytes);
        self.owns_data = false;
        self.shared = shared;
        self.backing_bytes = bytes.len;
    }

    /// The owned host allocation, at the alignment it was allocated with.
    fn ownedBytes(self: *const Self) []align(64) u8 {
        std.debug.assert(self.owns_data);
        return @alignCast(self.data);
    }

    /// Let go of the host bytes: free them if owned, release them if shared (and give
    /// a file mapping's pages back to the OS, see `SharedBytes.discard`).
    pub fn dropHostBytes(self: *Self) void {
        if (self.data.len != 0 and self.owns_data) self.allocator.free(self.ownedBytes());
        if (self.shared) |s| {
            s.discard(self.data);
            s.release();
        }
        self.shared = null;
        self.data = &[_]u8{};
        self.owns_data = true;
    }

    /// Make the host bytes safe to write: shared bytes are taken back when nothing
    /// else holds them, else copied. A no-op for owned bytes.
    pub fn ensureWritable(self: *Self) StorageError!void {
        const s = self.shared orelse return;
        if (s.reclaim(self.data)) |heap| {
            self.data = heap;
            self.owns_data = true;
            self.shared = null;
            return;
        }
        _ = try self.promoteToOwned();
    }

    /// A reference to this host tensor's bytes that stays valid whatever later
    /// happens to the tensor: owned bytes become shared (the tensor keeps its own
    /// reference), and the caller gets one more. The caller releases it.
    pub fn shareBytes(self: *Self) StorageError!*SharedBytes {
        if (self.onDevice() or self.data.len == 0) return StorageError.InvalidArgument;
        if (self.shared == null) {
            if (!self.owns_data) return StorageError.InvalidArgument;
            self.shared = try SharedBytes.adoptHeap(self.allocator, self.ownedBytes());
            self.owns_data = false;
        }
        self.shared.?.retain();
        return self.shared.?;
    }

    /// Free this tensor's bytes, keeping metadata so the id stays valid for
    /// metadata-only uses (e.g. external-binding shape/dtype validation). Used to
    /// reclaim a weight that an optimization pass has derived away; executing
    /// against it afterward is a bug. Idempotent.
    pub fn releaseData(self: *Self) void {
        if (self.backing_owner != null) return;
        self.freeDeviceChunks();
        self.device = .{};
        self.dropHostBytes();
        self.backing_bytes = 0;
    }

    pub fn deinit(self: *Self) void {
        self.freeDeviceChunks();
        self.device = .{};
        self.dropHostBytes();
        self.backing_owner = null;
        self.backing_bytes = 0;
        self.shape_storage.deinit();
        self.shape = &[_]usize{};
        self.rank = 0;
    }

    /// Release the device buffers (through the borrowed `dev`) and the handle slice.
    fn freeDeviceChunks(self: *Self) void {
        if (self.chunk_handles.len != 0) {
            if (self.dev) |d| {
                for (self.chunk_handles) |h| d.free(h);
            }
            self.allocator.free(self.chunk_handles);
            self.chunk_handles = &[_]dm.DeviceHandle{};
        }
        self.dev = null;
    }

    pub fn isOwned(self: *const Self) bool {
        return self.owns_data;
    }

    /// True when the tensor's bytes live on a non-cpu device (host `data` freed).
    pub fn onDevice(self: *const Self) bool {
        return self.device.kind != .cpu;
    }

    pub fn elemCount(self: *const Self) usize {
        var n: usize = 1;
        for (self.shape) |d| n *= d;
        return n;
    }

    /// Make axis `axis` hold `size` elements, for a tensor whose bytes already do (so
    /// their count cannot overflow).
    pub fn setAxis(self: *Self, axis: usize, size: usize) void {
        self.shape_storage.slice()[axis] = size;
        self.shape = self.shape_storage.constSlice();
        self.chunk_rows = self.shape[0];
        self.byte_len = self.rowsByteLen(self.shape[0]) catch unreachable;
    }

    /// Bytes of the packed layout's first `rows` rows of dim 0. A chunk holds whole
    /// blocks (checked at init), so this is also where row `rows` starts. A grouped
    /// order fills up the last group of each matrix.
    fn rowsByteLen(self: *const Self, rows: usize) StorageError!usize {
        var shape: [INLINE_RANK]usize = undefined;
        @memcpy(shape[0..self.shape.len], self.shape);
        shape[0] = rows;
        const matrix_rows = self.shape.len -| 2;
        shape[matrix_rows] = self.block_order.wholeGroups(shape[matrix_rows]);
        return utils.packedBytes(self.dtype, shape[0..self.shape.len], self.quant_axis) catch StorageError.InvalidArgument;
    }

    pub fn chunkCount(self: *const Self) usize {
        return (self.shape[0] + self.chunk_rows - 1) / self.chunk_rows;
    }

    /// Where chunk `i` sits in the packed layout.
    pub fn chunk(self: *const Self, i: usize) Chunk {
        const first = i * self.chunk_rows;
        const rows = @min(self.chunk_rows, self.shape[0] - first);
        // Never more than `byte_len`, which `init` checked.
        const offset = self.rowsByteLen(first) catch unreachable;
        const len = self.rowsByteLen(rows) catch unreachable;
        return .{ .offset = offset, .len = len, .rows = rows };
    }

    pub fn promoteToOwned(self: *Self) StorageError!bool {
        // Nothing to promote when the bytes live on a device (no host buffer).
        if (self.onDevice()) return false;
        if (self.owns_data) return false;

        const owned_copy: []align(64) u8 = self.allocator.alignedAlloc(u8, std.mem.Alignment.fromByteUnits(64), self.data.len) catch return StorageError.OutOfMemory;
        @memcpy(owned_copy, self.data);
        self.dropHostBytes();
        self.data = owned_copy;
        self.owns_data = true;
        return true;
    }

    /// Grow one axis of a host tensor, keeping every existing element where it is in
    /// logical coordinates; new positions are zero. Scalar dtypes only.
    pub fn growAxisPreserveScalar(self: *Self, axis: usize, new_size: usize) StorageError!void {
        const rank: usize = self.rank;
        if (rank == 0 or axis >= rank) return StorageError.InvalidArgument;
        if (self.dtype.info().is_quantized) return StorageError.InvalidArgument;
        // Host-bytes only. A device tensor grows through
        // `StorageManager.ensureTensorAxisCapacity`, which stays on the device.
        if (self.onDevice()) return StorageError.InvalidArgument;

        const old_size: usize = self.shape[axis];
        if (new_size < old_size) return StorageError.InvalidArgument;
        if (new_size == old_size) return;

        // [outer, axis, inner]: each outer index is one contiguous run of `axis * inner`.
        const eb: usize = self.dtype.info().block_bytes;
        var outer: usize = 1;
        for (self.shape[0..axis]) |d| outer *= d;
        var inner: usize = 1;
        for (self.shape[axis + 1 ..]) |d| inner *= d;
        const old_run = old_size * inner * eb;
        const new_run = new_size * inner * eb;
        const new_bytes = std.math.mul(usize, outer, new_run) catch return StorageError.InvalidArgument;

        const data: []align(64) u8 = self.allocator.alignedAlloc(u8, std.mem.Alignment.fromByteUnits(64), new_bytes) catch return StorageError.OutOfMemory;
        @memset(data, 0);
        for (0..outer) |o| @memcpy(data[o * new_run ..][0..old_run], self.data[o * old_run ..][0..old_run]);

        self.dropHostBytes();
        self.data = data;
        self.owns_data = true;
        self.backing_bytes = new_bytes;
        self.setAxis(axis, new_size);
    }

    /// The host bytes, as `data` names them: the whole packed layout.
    fn hostBytes(self: *const Self, need: usize) StorageError![]u8 {
        if (self.onDevice()) return StorageError.InvalidArgument; // bytes live on the device; read them back first
        if (self.data.len < need) return StorageError.InvalidArgument;
        return self.data[0..need];
    }

    /// Writes a packed row-major scalar tensor.
    pub fn writeFromPackedScalar(self: *Self, packed_bytes: []const u8) StorageError!void {
        if (self.dtype.info().is_quantized) return StorageError.InvalidArgument;
        return self.writeBytes(0, packed_bytes, true);
    }

    /// Reads the tensor back as packed row-major scalars.
    pub fn readToPackedScalar(self: *const Self, out: []u8) StorageError!void {
        if (self.dtype.info().is_quantized) return StorageError.InvalidArgument;
        return self.readBytes(0, out, true);
    }

    /// Read elements `[first_elem, first_elem + out.len / elem_bytes)` of the packed
    /// row-major layout; the ranged counterpart of `readToPackedScalar`.
    pub fn readScalarRange(self: *const Self, first_elem: usize, out: []u8) StorageError!void {
        const di = self.dtype.info();
        if (di.is_quantized) return StorageError.InvalidArgument;
        return self.readBytes(first_elem * di.block_bytes, out, false);
    }

    /// Write elements `[first_elem, first_elem + bytes.len / elem_bytes)` of the packed
    /// row-major layout; the ranged counterpart of `writeFromPackedScalar`.
    pub fn writeScalarRange(self: *Self, first_elem: usize, packed_bytes: []const u8) StorageError!void {
        const di = self.dtype.info();
        if (di.is_quantized) return StorageError.InvalidArgument;
        return self.writeBytes(first_elem * di.block_bytes, packed_bytes, false);
    }

    /// Writes a packed quant tensor: row-major over the block-space shape, each
    /// element one block.
    pub fn writeFromPackedQuant(self: *Self, packed_bytes: []const u8) StorageError!void {
        if (!self.dtype.info().is_quantized) return StorageError.InvalidArgument;
        return self.writeBytes(0, packed_bytes, true);
    }

    /// Reads the tensor back in the packed quant convention.
    pub fn readToPackedQuant(self: *const Self, out: []u8) StorageError!void {
        if (!self.dtype.info().is_quantized) return StorageError.InvalidArgument;
        return self.readBytes(0, out, true);
    }

    /// Copy `src` into the packed layout at byte `at`. `whole` takes exactly the
    /// tensor's bytes from the front of `src` (which may be longer).
    fn writeBytes(self: *Self, at: usize, src: []const u8, whole: bool) StorageError!void {
        const total = self.byte_len;
        try self.ensureWritable();
        const bytes = try self.hostBytes(total);
        const n = if (whole) total else src.len;
        if (src.len < n or at + n > total) return StorageError.InvalidArgument;
        @memcpy(bytes[at..][0..n], src[0..n]);
    }

    fn readBytes(self: *const Self, at: usize, out: []u8, whole: bool) StorageError!void {
        const total = self.byte_len;
        const bytes = try self.hostBytes(total);
        const n = if (whole) total else out.len;
        if (out.len < n or at + n > total) return StorageError.InvalidArgument;
        @memcpy(out[0..n], bytes[at..][0..n]);
    }
};

test "a chunked tensor's chunks are consecutive runs of its packed layout" {
    var t: Tensor = undefined;
    try t.init(std.testing.allocator, .f32, &.{ 10, 3 }, .{ .host_data = false, .chunk_rows = 4 });
    defer t.deinit();
    try std.testing.expectEqual(@as(usize, 3), t.chunkCount());
    try std.testing.expectEqual(Chunk{ .offset = 0, .len = 48, .rows = 4 }, t.chunk(0));
    try std.testing.expectEqual(Chunk{ .offset = 96, .len = 24, .rows = 2 }, t.chunk(2));
}

test "growing an axis keeps every element at its logical position" {
    var t: Tensor = undefined;
    try t.init(std.testing.allocator, .f32, &.{ 2, 2, 3 }, .{});
    defer t.deinit();
    const vals = [_]f32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    try t.writeFromPackedScalar(std.mem.sliceAsBytes(&vals));
    try t.growAxisPreserveScalar(1, 3);
    var out: [18]f32 = undefined;
    try t.readToPackedScalar(std.mem.sliceAsBytes(&out));
    try std.testing.expectEqualSlices(f32, &.{ 0, 1, 2, 3, 4, 5, 0, 0, 0, 6, 7, 8, 9, 10, 11, 0, 0, 0 }, &out);
}

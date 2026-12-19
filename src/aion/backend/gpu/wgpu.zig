// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
//! Thin, use-driven ergonomics over the translate-c'd wgpu.h (standard webgpu.h
//! + wgpu-native extensions). NOT a general WebGPU abstraction — it collapses
//! the three genuine footguns of the raw C API (callback+pump async,
//! status->error, StringView), owns the instance/adapter/device/queue lifetime,
//! and handles adapter (GPU) selection. Raw handles stay reachable via `wgpu.c`.

const std = @import("std");
const builtin = @import("builtin");
const profile = @import("../../profile.zig");

/// The translate-c'd wgpu.h: **types, enums and constants only** (`c.WGPU…`).
/// These are header-level declarations, so referencing them creates no link
/// dependency. wgpu *functions* are never called through `c` here: they go
/// through the table `fns` (see "How the backend reaches wgpu-native" below).
pub const c = @import("wgpu");

pub const Error = error{
    NoInstance,
    NoAdapter,
    NoDevice,
    AdapterTimeout,
    DeviceTimeout,
    MapTimeout,
    MapFailed,
    BufferCreate,
    BadAdapterIndex,
    /// The adapter lacks `shader-f16`; f16 tensors are stored and addressed natively.
    NoShaderF16,
    /// No wgpu runtime is installed yet (`useLinked` / `load` was never called).
    NoRuntime,
    /// A different wgpu runtime is already installed.
    RuntimeConflict,
    /// The library passed to `load` could not be opened, or lacks a function.
    LoadFailed,
};

// ── How the backend reaches wgpu-native ─────────────────────────────────────
// The core references ZERO wgpu symbols: every wgpu function goes through the
// table `fns`, and the host says once, explicitly, where the table comes from:
//
// - `useLinked()` (C: `aion_gpu_use_linked`): from wgpu-native linked into the
//   program, as a static library or an ordinary shared library. Only the code that
//   fills this table references wgpu (see `wgpu_procs.linked`), so a program that
//   never asks for it links without wgpu-native.
// - `load(path)` (C: `aion_gpu_load`): from the shared library at `path`, opened
//   at runtime. The Python package does this with the library its optional
//   `aion-wgpu` package ships, so a CPU-only install needs no wgpu at all.
//
// Until one of them runs, creating a GPU device fails with `error.NoRuntime`;
// nothing is searched for. Asking again for the same source is a no-op, and
// asking for a different one is `error.RuntimeConflict`.

const procs_mod = @import("wgpu_procs.zig");
pub const Procs = procs_mod.Procs;

var procs: Procs = undefined;

/// The wgpu dispatch table. Valid once a runtime is installed: every path that
/// calls wgpu starts at `Gpu.init`, which checks `installed()` first.
pub const fns = &procs;

const Source = union(enum) {
    none,
    linked,
    /// The path `load` opened (`loaded_path_buf[0..len]`).
    loaded: usize,
};

var source: Source = .none;
var loaded_path_buf: [4096]u8 = undefined;
var ready: std.atomic.Value(bool) = .init(false);
var install_lock: std.atomic.Mutex = .unlocked;

fn lockInstall() void {
    while (!install_lock.tryLock()) std.atomic.spinLoopHint();
}

/// Whether a runtime is installed, i.e. whether `fns` may be called.
pub fn installed() bool {
    return ready.load(.acquire);
}

/// Use wgpu-native linked into this program. The caller links it.
pub fn useLinked() Error!void {
    return installLinked(&procs_mod.linked());
}

/// Install a table built from linked symbols (`useLinked`, or the archive's
/// `aion_wgpu_linked` object through the C ABI).
pub fn installLinked(table: *const Procs) Error!void {
    lockInstall();
    defer install_lock.unlock();
    switch (source) {
        .none => {},
        .linked => return,
        .loaded => return Error.RuntimeConflict,
    }
    procs = table.*;
    source = .linked;
    ready.store(true, .release);
}

/// Open the wgpu-native shared library at `path` and use it.
pub fn load(path: []const u8) Error!void {
    lockInstall();
    defer install_lock.unlock();
    switch (source) {
        .none => {},
        .linked => return Error.RuntimeConflict,
        .loaded => |len| {
            if (std.mem.eql(u8, loaded_path_buf[0..len], path)) return;
            return Error.RuntimeConflict;
        },
    }
    if (path.len == 0 or path.len >= loaded_path_buf.len) return Error.LoadFailed;
    const handle = loader.open(path) orelse return Error.LoadFailed;
    var table: Procs = undefined;
    inline for (@typeInfo(Procs).@"struct".field_names) |field_name| {
        const sym = loader.symbol(handle, field_name) orelse {
            loader.close(handle);
            return Error.LoadFailed;
        };
        // dlsym/GetProcAddress hand back an align-1 opaque pointer; function
        // pointers require higher alignment on some targets (e.g. 4 on aarch64).
        // The address is a real code symbol, so the alignment cast is sound.
        @field(table, field_name) = @ptrCast(@alignCast(sym));
    }
    // The library stays open for the life of the process: device handles and
    // callbacks point into it.
    procs = table;
    @memcpy(loaded_path_buf[0..path.len], path);
    source = .{ .loaded = path.len };
    ready.store(true, .release);
}

// Minimal cross-platform dynamic loader. std.DynLib is `@compileError` on Windows
// in this Zig, so the Win32 loader is declared directly; POSIX uses libc
// `dlopen`/`dlsym` (already linked on non-Windows targets). Only the active
// platform's block is analyzed, so the Win32 externs never reach a POSIX build.
const is_windows = builtin.os.tag == .windows;
const LibHandle = if (is_windows) std.os.windows.HMODULE else *anyopaque;
const loader = if (is_windows) struct {
    extern "kernel32" fn LoadLibraryW(name: [*:0]const u16) callconv(.winapi) ?std.os.windows.HMODULE;
    extern "kernel32" fn GetProcAddress(module: std.os.windows.HMODULE, name: [*:0]const u8) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn FreeLibrary(module: std.os.windows.HMODULE) callconv(.winapi) i32;

    fn open(path: []const u8) ?LibHandle {
        var wbuf: [4096]u16 = undefined;
        if (path.len >= wbuf.len) return null;
        const n = std.unicode.utf8ToUtf16Le(wbuf[0 .. wbuf.len - 1], path) catch return null;
        wbuf[n] = 0;
        return LoadLibraryW(wbuf[0..n :0]);
    }
    fn symbol(handle: LibHandle, name: [:0]const u8) ?*const anyopaque {
        return GetProcAddress(handle, name.ptr);
    }
    fn close(handle: LibHandle) void {
        _ = FreeLibrary(handle);
    }
} else struct {
    fn open(path: []const u8) ?LibHandle {
        var buf: [4096]u8 = undefined;
        if (path.len >= buf.len) return null;
        @memcpy(buf[0..path.len], path);
        buf[path.len] = 0;
        return std.c.dlopen(buf[0..path.len :0].ptr, .{ .NOW = true });
    }
    fn symbol(handle: LibHandle, name: [:0]const u8) ?*const anyopaque {
        return std.c.dlsym(handle, name.ptr);
    }
    fn close(handle: LibHandle) void {
        _ = std.c.dlclose(handle);
    }
};

/// Which GPU to prefer when several are present (e.g. iGPU + discrete).
pub const Power = enum { default, low, high };

/// Force a particular graphics backend, or let wgpu choose.
pub const Backend = enum { any, vulkan, d3d12, metal, gl };

/// GPU selection. `adapter_index` (an index into `enumerateAdapters`) overrides power/backend.
pub const Options = struct {
    power: Power = .default,
    backend: Backend = .any,
    adapter_index: ?usize = null,
};

fn powerPref(p: Power) c.WGPUPowerPreference {
    return switch (p) {
        .default => c.WGPUPowerPreference_Undefined,
        .low => c.WGPUPowerPreference_LowPower,
        .high => c.WGPUPowerPreference_HighPerformance,
    };
}

fn backendType(b: Backend) c.WGPUBackendType {
    return switch (b) {
        .any => c.WGPUBackendType_Undefined,
        .vulkan => c.WGPUBackendType_Vulkan,
        .d3d12 => c.WGPUBackendType_D3D12,
        .metal => c.WGPUBackendType_Metal,
        .gl => c.WGPUBackendType_OpenGL,
    };
}

/// WGPUStringView over a Zig slice.
pub fn strv(s: []const u8) c.WGPUStringView {
    return .{ .data = s.ptr, .length = s.len };
}

/// Zig slice over a WGPUStringView (empty if null).
pub fn fromStrv(s: c.WGPUStringView) []const u8 {
    if (s.data == null or s.length == 0) return "";
    return s.data[0..s.length];
}

fn pumpUntil(instance: c.WGPUInstance, done: *const bool) bool {
    var i: usize = 0;
    while (!done.*) : (i += 1) {
        if (i > 1_000_000) return false;
        fns.wgpuInstanceProcessEvents(instance);
    }
    return true;
}

const AdapterReq = struct {
    done: bool = false,
    status: c.WGPURequestAdapterStatus = 0,
    adapter: c.WGPUAdapter = null,
};

fn onAdapter(status: c.WGPURequestAdapterStatus, adapter: c.WGPUAdapter, message: c.WGPUStringView, ud1: ?*anyopaque, ud2: ?*anyopaque) callconv(.c) void {
    _ = message;
    _ = ud2;
    const r: *AdapterReq = @ptrCast(@alignCast(ud1.?));
    r.status = status;
    r.adapter = adapter;
    r.done = true;
}

const DeviceReq = struct {
    done: bool = false,
    status: c.WGPURequestDeviceStatus = 0,
    device: c.WGPUDevice = null,
};

fn onDevice(status: c.WGPURequestDeviceStatus, device: c.WGPUDevice, message: c.WGPUStringView, ud1: ?*anyopaque, ud2: ?*anyopaque) callconv(.c) void {
    _ = message;
    _ = ud2;
    const r: *DeviceReq = @ptrCast(@alignCast(ud1.?));
    r.status = status;
    r.device = device;
    r.done = true;
}

const MapReq = struct {
    done: bool = false,
    status: c.WGPUMapAsyncStatus = 0,
};

fn onMap(status: c.WGPUMapAsyncStatus, message: c.WGPUStringView, ud1: ?*anyopaque, ud2: ?*anyopaque) callconv(.c) void {
    _ = message;
    _ = ud2;
    const r: *MapReq = @ptrCast(@alignCast(ud1.?));
    r.status = status;
    r.done = true;
}

fn onWorkDone(status: c.WGPUQueueWorkDoneStatus, message: c.WGPUStringView, ud1: ?*anyopaque, ud2: ?*anyopaque) callconv(.c) void {
    _ = status; // done either way: success, or the device is gone
    _ = message;
    _ = ud2;
    const done: *bool = @ptrCast(@alignCast(ud1.?));
    done.* = true;
}

/// One enumerated GPU's identity (for selection / display).
pub const AdapterDesc = struct {
    name: [128]u8 = undefined,
    name_len: usize = 0,
    backend: c.WGPUBackendType = 0,
    kind: c.WGPUAdapterType = 0,
    vendor_id: u32 = 0,
    /// Whether aion can run on it: `Gpu.init` requires `shader-f16`.
    supported: bool = false,

    pub fn nameSlice(self: *const AdapterDesc) []const u8 {
        return self.name[0..self.name_len];
    }
    pub fn backendName(self: *const AdapterDesc) []const u8 {
        return switch (self.backend) {
            c.WGPUBackendType_Vulkan => "Vulkan",
            c.WGPUBackendType_D3D12 => "D3D12",
            c.WGPUBackendType_Metal => "Metal",
            c.WGPUBackendType_OpenGL => "OpenGL",
            else => "?",
        };
    }
    pub fn kindName(self: *const AdapterDesc) []const u8 {
        return switch (self.kind) {
            c.WGPUAdapterType_DiscreteGPU => "discrete",
            c.WGPUAdapterType_IntegratedGPU => "integrated",
            c.WGPUAdapterType_CPU => "cpu",
            else => "unknown",
        };
    }
};

pub fn describeAdapter(adapter: c.WGPUAdapter) AdapterDesc {
    var d: AdapterDesc = .{};
    var info: c.WGPUAdapterInfo = std.mem.zeroes(c.WGPUAdapterInfo);
    if (fns.wgpuAdapterGetInfo(adapter, &info) == c.WGPUStatus_Success) {
        const name = fromStrv(info.device);
        d.name_len = @min(name.len, d.name.len);
        @memcpy(d.name[0..d.name_len], name[0..d.name_len]);
        d.backend = info.backendType;
        d.kind = info.adapterType;
        d.vendor_id = info.vendorID;
        fns.wgpuAdapterInfoFreeMembers(info);
    }
    d.supported = fns.wgpuAdapterHasFeature(adapter, c.WGPUFeatureName_ShaderF16) != 0;
    return d;
}

/// How many adapters `Options.adapter_index` can name.
pub const max_adapters = 16;

/// Describe every adapter wgpu-native reports (at most `max_adapters`), in the
/// order `Options.adapter_index` counts them: entry i is adapter_index i. The same
/// GPU can appear once per backend (e.g. Vulkan and OpenGL). Fills `out` and
/// returns how many there are, which may exceed `out.len`.
pub fn enumerateAdapters(out: []AdapterDesc) Error!usize {
    if (!installed()) return Error.NoRuntime;
    const instance = fns.wgpuCreateInstance(null) orelse return Error.NoInstance;
    defer fns.wgpuInstanceRelease(instance);
    var bufs: [max_adapters]c.WGPUAdapter = undefined;
    const n = listAdapters(instance, &bufs);
    for (bufs[0..n], 0..) |a, i| {
        if (i < out.len) out[i] = describeAdapter(a);
        fns.wgpuAdapterRelease(a);
    }
    return n;
}

/// Enumerate all adapters into `buf`; returns how many were written. Adapters
/// are owned by the caller (release with `fns.wgpuAdapterRelease`).
pub fn listAdapters(instance: c.WGPUInstance, buf: []c.WGPUAdapter) usize {
    const total = fns.wgpuInstanceEnumerateAdapters(instance, null, null);
    const n = @min(total, buf.len);
    if (n == 0) return 0;
    _ = fns.wgpuInstanceEnumerateAdapters(instance, null, buf.ptr);
    return n;
}

/// The device limits this backend actually cares about (subset of `WGPULimits`).
/// Defaults are the WebGPU spec MINIMUMS — every conformant device guarantees at
/// least these, so they're a safe floor if a query ever fails.
pub const Limits = struct {
    /// `maxComputeWorkgroupStorageSize` — shared-memory bytes per workgroup.
    max_shared_bytes: u32 = 16384,
    /// `maxStorageBufferBindingSize` — largest storage buffer bindable in a shader.
    max_storage_binding_bytes: u64 = 134217728, // 128 MiB
    /// `maxComputeInvocationsPerWorkgroup` — threads per workgroup.
    max_invocations: u32 = 256,
    max_workgroup_size_x: u32 = 256,
    /// The device multiplies 8x8 f32 tiles on its matrix units (wgpu's
    /// cooperative matrices: Apple's simdgroup matrices), the configuration the
    /// matrix kernels are written for (`Gpu.hasMatrixF32`).
    matrix_f32: bool = false,
    /// The device multiplies 16x16x16 f16 tiles into f32 (NVIDIA's tensor cores
    /// through Vulkan), what the `_mx16` kernels are written for
    /// (`Gpu.hasMatrixF16`). Metal does not report this shape; naga 29 also
    /// types that mixed product wrongly there (fixed in gfx-rs/wgpu#9629, wgpu
    /// 30). On the M5, f16 tiles run at the f32 rate (2.87 vs 2.75 TFLOPS on a
    /// 2048^3 GEMM), so they would only save memory traffic there.
    matrix_f16: bool = false,

    fn fromWgpu(l: c.WGPULimits) Limits {
        var out: Limits = .{};
        // Ignore UNDEFINED sentinels (keep the safe spec-minimum default).
        if (l.maxComputeWorkgroupStorageSize != c.WGPU_LIMIT_U32_UNDEFINED) out.max_shared_bytes = l.maxComputeWorkgroupStorageSize;
        if (l.maxStorageBufferBindingSize != c.WGPU_LIMIT_U64_UNDEFINED) out.max_storage_binding_bytes = l.maxStorageBufferBindingSize;
        if (l.maxComputeInvocationsPerWorkgroup != c.WGPU_LIMIT_U32_UNDEFINED) out.max_invocations = l.maxComputeInvocationsPerWorkgroup;
        if (l.maxComputeWorkgroupSizeX != c.WGPU_LIMIT_U32_UNDEFINED) out.max_workgroup_size_x = l.maxComputeWorkgroupSizeX;
        return out;
    }
};

/// Owns the WebGPU instance/adapter/device/queue. One `deinit` tears it down.
pub const Gpu = struct {
    instance: c.WGPUInstance,
    adapter: c.WGPUAdapter,
    device: c.WGPUDevice,
    queue: c.WGPUQueue,
    /// Granted device limits (used to gate kernel configs per GPU).
    limits: Limits = .{},
    /// True when the device was opened with the standard timestamp-query feature.
    timestamp_query: bool = false,

    pub fn init(opts: Options) Error!Gpu {
        if (!installed()) return Error.NoRuntime;
        const instance = fns.wgpuCreateInstance(null) orelse return Error.NoInstance;
        errdefer fns.wgpuInstanceRelease(instance);

        const adapter = try pickAdapter(instance, opts);
        errdefer fns.wgpuAdapterRelease(adapter);

        // Learn what the adapter supports, then REQUEST those limits so a capable
        // GPU grants more than the spec-minimum defaults (e.g. >16KB shared memory,
        // which lets larger kernel tiles become usable). Requesting exactly the
        // adapter's reported limits is always valid; if the request fails for any
        // reason we retry with null (spec defaults).
        var adapter_limits: c.WGPULimits = std.mem.zeroes(c.WGPULimits);
        const have_adapter_limits = fns.wgpuAdapterGetLimits(adapter, &adapter_limits) == c.WGPUStatus_Success;

        // shader-f16 is required, not probed: f16 tensors are bound as `array<f16>`.
        if (fns.wgpuAdapterHasFeature(adapter, c.WGPUFeatureName_ShaderF16) == 0) return Error.NoShaderF16;

        const matrix_shapes = matrixShapes(adapter);
        const wanted: Optional = .{
            .timestamps = fns.wgpuAdapterHasFeature(adapter, c.WGPUFeatureName_TimestampQuery) != 0,
            .matrix = Optional.can_enable_experimental and (matrix_shapes.f32 or matrix_shapes.f16),
        };
        const lim: ?*const c.WGPULimits = if (have_adapter_limits) &adapter_limits else null;
        // An adapter may advertise an optional feature and still reject it at
        // device creation (a runtime library older than these headers refuses
        // experimental ones). Neither is needed to execute, so they are dropped
        // in turn: the matrix units first, then profiling.
        const attempts = [_]Optional{ wanted, .{ .timestamps = wanted.timestamps }, .{} };
        var optional: Optional = .{};
        const device = for (attempts) |attempt| {
            optional = attempt;
            if (requestDevice(instance, adapter, lim, attempt) orelse requestDevice(instance, adapter, null, attempt)) |d| break d;
        } else return Error.NoDevice;
        errdefer fns.wgpuDeviceRelease(device);

        // Re-query the GRANTED limits (may be the requested ones, or defaults).
        var granted: Limits = .{};
        var dev_limits: c.WGPULimits = std.mem.zeroes(c.WGPULimits);
        if (fns.wgpuDeviceGetLimits(device, &dev_limits) == c.WGPUStatus_Success) {
            granted = Limits.fromWgpu(dev_limits);
        }
        granted.matrix_f32 = optional.matrix and matrix_shapes.f32;
        granted.matrix_f16 = optional.matrix and matrix_shapes.f16;

        const queue = fns.wgpuDeviceGetQueue(device);
        return .{ .instance = instance, .adapter = adapter, .device = device, .queue = queue, .limits = granted, .timestamp_query = optional.timestamps };
    }

    /// Features a device is opened with when the adapter has them.
    const Optional = struct {
        timestamps: bool = false,
        matrix: bool = false,

        /// Cooperative matrices are experimental in wgpu, which a device has to
        /// opt into; headers without the switch cannot ask for them.
        const can_enable_experimental = @hasField(c.WGPUDeviceExtras, "experimentalFeaturesEnabled");
    };

    const MatrixShapes = struct { f32: bool = false, f16: bool = false };

    /// Which of the two tile configurations the matrix kernels use `adapter`
    /// multiplies: 8x8x8 f32 into f32 (Apple), 16x16x16 f16 into f32 (NVIDIA on
    /// Vulkan). The cooperative-matrix feature alone does not say: it is set for
    /// any configuration.
    fn matrixShapes(adapter: c.WGPUAdapter) MatrixShapes {
        if (fns.wgpuAdapterHasFeature(adapter, c.WGPUNativeFeature_CooperativeMatrix) == 0) return .{};
        const n = fns.wgpuAdapterGetCooperativeMatrixProperties(adapter, null);
        const props = std.heap.page_allocator.alloc(c.WGPUCooperativeMatrixProperties, n) catch return .{};
        defer std.heap.page_allocator.free(props);
        _ = fns.wgpuAdapterGetCooperativeMatrixProperties(adapter, props.ptr);
        var out: MatrixShapes = .{};
        for (props) |p| {
            const acc_f32 = p.crType == c.WGPUCooperativeScalarType_F32;
            if (p.mSize == 8 and p.nSize == 8 and p.kSize == 8 and acc_f32 and
                p.abType == c.WGPUCooperativeScalarType_F32) out.f32 = true;
            if (p.mSize == 16 and p.nSize == 16 and p.kSize == 16 and acc_f32 and
                p.abType == c.WGPUCooperativeScalarType_F16) out.f16 = true;
        }
        return out;
    }

    /// Request a device from `adapter` with optional `required` limits. Returns null
    /// on timeout/failure (caller decides whether to retry with relaxed limits).
    fn requestDevice(instance: c.WGPUInstance, adapter: c.WGPUAdapter, required: ?*const c.WGPULimits, optional: Optional) ?c.WGPUDevice {
        var desc: c.WGPUDeviceDescriptor = std.mem.zeroes(c.WGPUDeviceDescriptor);
        desc.requiredLimits = required;
        var required_features: [3]c.WGPUFeatureName = undefined;
        required_features[0] = c.WGPUFeatureName_ShaderF16;
        desc.requiredFeatureCount = 1;
        if (optional.timestamps) {
            required_features[desc.requiredFeatureCount] = c.WGPUFeatureName_TimestampQuery;
            desc.requiredFeatureCount += 1;
        }
        if (optional.matrix) {
            required_features[desc.requiredFeatureCount] = c.WGPUNativeFeature_CooperativeMatrix;
            desc.requiredFeatureCount += 1;
        }
        desc.requiredFeatures = &required_features;
        // Shrink the allocator's suballocation blocks. wgpu's default hint
        // (Performance) commits 128 MiB device + 64 MiB host blocks for the
        // handful of tiny internal allocations made at device open (~200 MiB
        // idle on NVIDIA), and rounds all committed memory up to 256 MiB
        // steps. Manual growth 4->256 MiB keeps the idle footprint ~17 MiB
        // while steady-state blocks still reach full size, and load-time (not
        // per-frame) allocation makes the extra block count free. Guarded:
        // headers from before wgpu-native#619 have no memoryHints, so this
        // compiles to a no-op against them.
        var extras: c.WGPUDeviceExtras = std.mem.zeroes(c.WGPUDeviceExtras);
        extras.chain.sType = c.WGPUSType_DeviceExtras;
        desc.nextInChain = &extras.chain;
        if (comptime @hasField(c.WGPUDeviceExtras, "memoryHints")) {
            const MiB = 1024 * 1024;
            extras.memoryHints = c.WGPUMemoryHints_Manual;
            extras.suballocatedDeviceMemoryBlockSizeStart = 4 * MiB;
            extras.suballocatedDeviceMemoryBlockSizeEnd = 256 * MiB;
        }
        if (comptime Optional.can_enable_experimental) extras.experimentalFeaturesEnabled = @intFromBool(optional.matrix);
        var dreq: DeviceReq = .{};
        _ = fns.wgpuAdapterRequestDevice(adapter, &desc, .{
            .nextInChain = null,
            .mode = c.WGPUCallbackMode_AllowProcessEvents,
            .callback = onDevice,
            .userdata1 = &dreq,
            .userdata2 = null,
        });
        if (!pumpUntil(instance, &dreq.done)) return null;
        if (dreq.status != c.WGPURequestDeviceStatus_Success or dreq.device == null) return null;
        return dreq.device;
    }

    fn pickAdapter(instance: c.WGPUInstance, opts: Options) Error!c.WGPUAdapter {
        // Explicit index: enumerate and select, releasing the rest.
        if (opts.adapter_index) |want| {
            var bufs: [max_adapters]c.WGPUAdapter = undefined;
            const n = listAdapters(instance, &bufs);
            if (want >= n) {
                for (bufs[0..n]) |a| fns.wgpuAdapterRelease(a);
                return Error.BadAdapterIndex;
            }
            for (bufs[0..n], 0..) |a, i| {
                if (i != want) fns.wgpuAdapterRelease(a);
            }
            return bufs[want];
        }

        // Otherwise request by power preference + optional backend.
        var areq: AdapterReq = .{};
        const ro: c.WGPURequestAdapterOptions = .{
            .nextInChain = null,
            .featureLevel = c.WGPUFeatureLevel_Undefined,
            .powerPreference = powerPref(opts.power),
            .forceFallbackAdapter = 0,
            .backendType = backendType(opts.backend),
            .compatibleSurface = null,
        };
        _ = fns.wgpuInstanceRequestAdapter(instance, &ro, .{
            .nextInChain = null,
            .mode = c.WGPUCallbackMode_AllowProcessEvents,
            .callback = onAdapter,
            .userdata1 = &areq,
            .userdata2 = null,
        });
        if (!pumpUntil(instance, &areq.done)) return Error.AdapterTimeout;
        if (areq.status != c.WGPURequestAdapterStatus_Success or areq.adapter == null) return Error.NoAdapter;
        return areq.adapter;
    }

    pub fn deinit(self: *Gpu) void {
        fns.wgpuQueueRelease(self.queue);
        fns.wgpuDeviceRelease(self.device);
        fns.wgpuAdapterRelease(self.adapter);
        fns.wgpuInstanceRelease(self.instance);
        self.* = undefined;
    }

    /// Identity of the selected adapter (for logging).
    pub fn describe(self: *Gpu) AdapterDesc {
        return describeAdapter(self.adapter);
    }

    /// How long a map wait spins before it starts sleeping between polls, how long
    /// each sleep is, and how long it waits at all before calling the device hung.
    const MAP_SPIN_NS: u64 = 50 * std.time.ns_per_us;
    const MAP_SLICE_NS: u64 = 50 * std.time.ns_per_us;
    const MAP_TIMEOUT_NS: u64 = 60 * std.time.ns_per_s;

    /// Map `buffer` and block until the callback fires.
    ///
    /// `devicePoll(wait)` parks the thread but returns only ~1.2 ms after the work
    /// it waits on completed (Metal's wait sleeps in whole milliseconds), which is a
    /// real slice of a decode step. So the wait never blocks inside wgpu: it polls
    /// without waiting, spinning while the work may be moments from done and then
    /// sleeping `MAP_SLICE_NS` between polls. It returns within a slice of completion
    /// however long the work runs, without holding a core meanwhile. Either way this
    /// covers the submits the copy depends on: no separate drain.
    pub fn mapBlocking(self: *Gpu, buffer: c.WGPUBuffer, mode: c.WGPUMapMode, offset: usize, size: usize) Error!void {
        var mreq: MapReq = .{};
        _ = fns.wgpuBufferMapAsync(buffer, mode, offset, size, .{
            .nextInChain = null,
            .mode = c.WGPUCallbackMode_AllowProcessEvents,
            .callback = onMap,
            .userdata1 = &mreq,
            .userdata2 = null,
        });

        const start = profile.nowNs();
        var spins: usize = 0;
        while (!self.pollMap(&mreq)) : (spins += 1) {
            // Reading the clock costs about as much as the poll; check it sparsely.
            if (spins % 64 == 0 and profile.nowNs() - start > MAP_SPIN_NS) break;
        }
        const io = std.Io.Threaded.global_single_threaded.io();
        while (!self.pollMap(&mreq)) {
            if (profile.nowNs() - start > MAP_TIMEOUT_NS) return Error.MapTimeout;
            std.Io.sleep(io, .fromNanoseconds(MAP_SLICE_NS), .awake) catch {};
        }
        if (mreq.status != c.WGPUMapAsyncStatus_Success) return Error.MapFailed;
    }

    /// Block until everything submitted has run, returning within a slice of its
    /// completion: the same spin-then-sleep as `mapBlocking`, for a caller timing
    /// the work, whom a whole-millisecond wait inside wgpu would blur.
    ///
    /// Completion is the queue's work-done callback. A non-blocking
    /// `wgpuDevicePoll` reporting an empty queue is not: on NVIDIA/Vulkan it says
    /// so while submitted work is still running, which had the autotuner timing
    /// how fast the CPU records, and leaving seconds of trials queued behind it.
    pub fn waitIdle(self: *Gpu) void {
        var done = false;
        _ = fns.wgpuQueueOnSubmittedWorkDone(self.queue, .{
            .nextInChain = null,
            .mode = c.WGPUCallbackMode_AllowProcessEvents,
            .callback = onWorkDone,
            .userdata1 = &done,
            .userdata2 = null,
        });
        const start = profile.nowNs();
        var spins: usize = 0;
        while (!self.pollDone(&done)) : (spins += 1) {
            if (spins % 64 == 0 and profile.nowNs() - start > MAP_SPIN_NS) break;
        }
        const io = std.Io.Threaded.global_single_threaded.io();
        while (!self.pollDone(&done)) {
            if (profile.nowNs() - start > MAP_TIMEOUT_NS) return;
            std.Io.sleep(io, .fromNanoseconds(MAP_SLICE_NS), .awake) catch {};
        }
    }

    /// One non-blocking poll; true once `done`'s callback has fired.
    fn pollDone(self: *Gpu, done: *const bool) bool {
        _ = fns.wgpuDevicePoll(self.device, 0, null); // wait = false
        fns.wgpuInstanceProcessEvents(self.instance);
        return @as(*const volatile bool, done).*;
    }

    /// One non-blocking poll; true once the map's callback has fired.
    fn pollMap(self: *Gpu, mreq: *const MapReq) bool {
        _ = fns.wgpuDevicePoll(self.device, 0, null); // wait = false
        fns.wgpuInstanceProcessEvents(self.instance);
        return mreq.done;
    }

    /// Read `dst.len` bytes from device `src` (at `src_offset`) into host `dst`,
    /// staging through a temporary mappable buffer and blocking on completion.
    /// Owns the full lifetime — encoder, command buffer, and staging buffer are
    /// all released. (Storage buffers aren't MAP_READ, hence the copy.)
    pub fn readBuffer(self: *Gpu, src: c.WGPUBuffer, src_offset: u64, dst: []u8) Error!void {
        const staging = try createBuffer(self.device, dst.len, c.WGPUBufferUsage_MapRead | c.WGPUBufferUsage_CopyDst);
        defer fns.wgpuBufferRelease(staging);

        const enc = fns.wgpuDeviceCreateCommandEncoder(self.device, null);
        fns.wgpuCommandEncoderCopyBufferToBuffer(enc, src, src_offset, staging, 0, dst.len);
        const cmd = fns.wgpuCommandEncoderFinish(enc, null);
        fns.wgpuCommandEncoderRelease(enc);
        fns.wgpuQueueSubmit(self.queue, 1, &cmd);
        fns.wgpuCommandBufferRelease(cmd);

        // `mapBlocking` waits on the device, so it also covers the compute that
        // produced `src` and the copy above — no separate drain.
        try self.mapBlocking(staging, c.WGPUMapMode_Read, 0, dst.len);
        const mapped = fns.wgpuBufferGetConstMappedRange(staging, 0, dst.len) orelse return Error.MapFailed;
        @memcpy(dst, @as([*]const u8, @ptrCast(mapped))[0..dst.len]);
        fns.wgpuBufferUnmap(staging);
    }
};

/// Create a buffer with the given byte size + usage flags.
pub fn createBuffer(device: c.WGPUDevice, size: u64, usage: c.WGPUBufferUsage) Error!c.WGPUBuffer {
    var bd: c.WGPUBufferDescriptor = std.mem.zeroes(c.WGPUBufferDescriptor);
    bd.usage = usage;
    bd.size = size;
    return fns.wgpuDeviceCreateBuffer(device, &bd) orelse Error.BufferCreate;
}

/// Create a uniform buffer (host-writable via `wgpuQueueWriteBuffer`). Uniform
/// buffers carry kernel parameters (shapes/strides/scalars) so shaders don't have
/// to infer them from `arrayLength`. WebGPU requires uniform buffer bindings be a
/// multiple of 16 bytes; callers round `size` up accordingly.
pub fn createUniformBuffer(device: c.WGPUDevice, size: u64) Error!c.WGPUBuffer {
    return createBuffer(device, size, c.WGPUBufferUsage_Uniform | c.WGPUBufferUsage_CopyDst);
}

// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");

const api = @import("api/api.zig");
const graph_mod = @import("graph/graph.zig");
const types = @import("backend/types.zig");
const window = @import("graph/window.zig");
const pkg_types = @import("storage/aion_file/types.zig");

/// Every allocation behind the C ABI. `page_allocator` syscalls on each alloc
/// and free, which dominated per-inference time; `smp_allocator` is the
/// process-wide, thread-safe allocator built for this.
const library_allocator: std.mem.Allocator = std.heap.smp_allocator;
const diagnostic = @import("diagnostic.zig");
const enable_gpu = @import("build_options").enable_gpu;
/// From build.zig.zon's `.version`.
const version = @import("build_options").version;
const wgpu = if (enable_gpu) @import("backend/gpu/wgpu.zig") else struct {};

pub const AionStatus = enum(c_int) {
    AION_OK = 0,
    AION_INVALID_ARGUMENT = 1,
    AION_OUT_OF_MEMORY = 2,
    AION_UNSUPPORTED = 3,
    AION_INTERNAL_ERROR = 4,
};

pub const AionDType = enum(c_int) {
    AION_DTYPE_F32 = 0,
    AION_DTYPE_F16 = 1,
    AION_DTYPE_I8 = 2,
    AION_DTYPE_Q8_0 = 4,
    AION_DTYPE_I32 = 5,
};

pub const AionDeviceKind = enum(c_int) {
    AION_DEVICE_CPU = 0,
    AION_DEVICE_GPU = 1,
};

pub const AionGpuPower = enum(c_int) {
    AION_GPU_POWER_DEFAULT = 0,
    AION_GPU_POWER_LOW = 1,
    AION_GPU_POWER_HIGH = 2,
};

pub const AionGpuBackend = enum(c_int) {
    AION_GPU_BACKEND_ANY = 0,
    AION_GPU_BACKEND_VULKAN = 1,
    AION_GPU_BACKEND_D3D12 = 2,
    AION_GPU_BACKEND_METAL = 3,
    AION_GPU_BACKEND_GL = 4,
};

/// Per-GPU creation options mirrored from `api.GpuOptions`.
/// `adapter_index < 0` means "auto" (no explicit adapter).
pub const AionGpuAdapterKind = enum(c_int) {
    AION_GPU_ADAPTER_UNKNOWN = 0,
    AION_GPU_ADAPTER_DISCRETE = 1,
    AION_GPU_ADAPTER_INTEGRATED = 2,
    AION_GPU_ADAPTER_CPU = 3,
};

pub const AionGpuAdapterInfo = extern struct {
    name: [128]u8,
    vendor_id: u32,
    backend: AionGpuBackend,
    kind: AionGpuAdapterKind,
    supported: u8,
    _pad: [3]u8 = @splat(0),
};

pub const AionGpuOptions = extern struct {
    power: AionGpuPower = .AION_GPU_POWER_DEFAULT,
    backend: AionGpuBackend = .AION_GPU_BACKEND_ANY,
    adapter_index: i32 = -1,
};

pub const AionContext = struct {
    allocator: std.mem.Allocator = library_allocator,
    ctx: api.Context = undefined,
    /// Guards everything a context's objects share: its store (tensors and
    /// weights), its models' compiled plans, its devices' allocators. Every call
    /// that reaches them holds it; a session's run lets go of it while its program
    /// executes, and an output read while it waits on the device, so sessions on
    /// different threads run at the same time. Calls that touch only one session
    /// (its position, its state) or a handle's fixed facts (a tensor's shape, a
    /// model's signature) do not take it: a session is one thread's at a time.
    lock: std.Io.Mutex = .init,

    fn init(thread_count: usize, lanes: usize, gpus: []const api.GpuOptions) !AionContext {
        var out: AionContext = .{};
        out.ctx = try api.Context.init(out.allocator, .{ .thread_count = thread_count, .lanes = lanes, .gpus = gpus });
        return out;
    }

    fn enter(self: *AionContext) void {
        std.Io.Threaded.mutexLockUncancelable(&self.lock);
    }

    fn leave(self: *AionContext) void {
        std.Io.Threaded.mutexUnlock(&self.lock);
    }

    fn deinit(self: *AionContext) void {
        self.ctx.deinit();
        self.* = undefined;
    }
};

// The calling thread's last error, like errno: one context may be driven from
// several threads, and a failure belongs to whoever made the call. Every export
// that returns a status runs between beginCall and endCall, so each call starts
// with no error and each failure leaves a message that names the call: the
// detail a failure records (setLastError, fail), or else just its status.
threadlocal var current_call: []const u8 = "";
threadlocal var last_err_buf: [1024]u8 = @splat(0);
threadlocal var last_err_len: usize = 0;

fn beginCall(comptime call: []const u8) void {
    current_call = call;
    diagnostic.current().clear();
    last_err_len = 0;
    last_err_buf[0] = 0;
}

fn endCall(status: AionStatus) AionStatus {
    if (status != .AION_OK and last_err_len == 0) writeLastError("{s}", .{switch (status) {
        .AION_OK => unreachable,
        .AION_INVALID_ARGUMENT => "InvalidArgument",
        .AION_OUT_OF_MEMORY => "OutOfMemory",
        .AION_UNSUPPORTED => "Unsupported",
        .AION_INTERNAL_ERROR => "InternalError",
    }});
    return status;
}

/// Record why the current call failed: the diagnostic when one was recorded,
/// else the error's name.
fn setLastError(err: anyerror) void {
    const d = diagnostic.current();
    if (d.phase != .none) writeLastError("{s}", .{d.message()}) else writeLastError("{s}", .{@errorName(err)});
}

/// Fail the current call with `status`, saying why.
fn fail(status: AionStatus, comptime fmt: []const u8, args: anytype) AionStatus {
    writeLastError(fmt, args);
    return status;
}

/// Truncation is not an error here: the call's name and the start of the detail
/// are the part that matters.
fn writeLastError(comptime fmt: []const u8, args: anytype) void {
    const cap = last_err_buf.len - 1;
    const head = std.fmt.bufPrint(last_err_buf[0..cap], "{s}: ", .{current_call}) catch last_err_buf[0..cap];
    const tail = std.fmt.bufPrint(last_err_buf[head.len..cap], fmt, args) catch last_err_buf[head.len..cap];
    last_err_len = head.len + tail.len;
    last_err_buf[last_err_len] = 0;
}

pub const AionTensor = struct {
    owner: *AionContext,
    tensor: api.Tensor,
};

/// A model's weights and compiled programs, shared by its sessions. Each session
/// holds a reference, so the model lives until the last of them and the caller's
/// own reference (`aion_model_destroy`) are gone.
pub const AionModel = struct {
    owner: *AionContext,
    model: api.Model,
    refs: std.atomic.Value(usize) = .init(1),

    fn retain(self: *AionModel) void {
        _ = self.refs.fetchAdd(1, .monotonic);
    }

    fn release(self: *AionModel) void {
        if (self.refs.fetchSub(1, .acq_rel) != 1) return;
        self.model.deinit();
        library_allocator.destroy(self);
    }
};

/// One request against a model: its inputs, recurrent state, position and outputs.
pub const AionSession = struct {
    model: *AionModel,
    session: api.Session,
};

fn newModelHandle(ctx: *AionContext, model: api.Model, out_model: *?*AionModel) AionStatus {
    const handle: *AionModel = library_allocator.create(AionModel) catch {
        var m = model;
        m.deinit();
        setLastError(error.OutOfMemory);
        return .AION_OUT_OF_MEMORY;
    };
    handle.* = .{ .owner = ctx, .model = model };
    out_model.* = handle;
    return .AION_OK;
}

fn mapError(err: anyerror) AionStatus {
    return switch (err) {
        error.InvalidArgument, error.InvalidGraph, error.RankMismatch, error.ShapeMismatch, error.DTypeMismatch, error.EmptyDimension, error.InvalidKernel, error.InvalidStride, error.InvalidDilation, error.InvalidPadding, error.InvalidLength, error.EmptyOutput => .AION_INVALID_ARGUMENT,
        error.OutOfMemory => .AION_OUT_OF_MEMORY,
        error.Unsupported => .AION_UNSUPPORTED,
        error.UnsupportedVersion => .AION_UNSUPPORTED,
        error.UnsupportedFeature => .AION_UNSUPPORTED,
        error.BackendUnavailable => .AION_UNSUPPORTED,
        error.InvalidFormat => .AION_INVALID_ARGUMENT,
        error.IoFailure => .AION_INTERNAL_ERROR,
        else => .AION_INTERNAL_ERROR,
    };
}

fn dtypeToC(dt: types.DType) AionDType {
    return switch (dt) {
        .f32 => .AION_DTYPE_F32,
        .f16 => .AION_DTYPE_F16,
        .i8 => .AION_DTYPE_I8,
        .q8_0 => .AION_DTYPE_Q8_0,
        .i32 => .AION_DTYPE_I32,
    };
}

fn dtypeFromC(dt: AionDType) ?types.DType {
    return switch (dt) {
        .AION_DTYPE_F32 => .f32,
        .AION_DTYPE_F16 => .f16,
        .AION_DTYPE_I8 => .i8,
        .AION_DTYPE_Q8_0 => .q8_0,
        .AION_DTYPE_I32 => .i32,
    };
}

fn deviceFromC(kind: AionDeviceKind, index: u32) api.DeviceSelector {
    return switch (kind) {
        .AION_DEVICE_CPU => .cpu,
        .AION_DEVICE_GPU => .{ .gpu = @as(usize, index) },
    };
}

fn gpuOptionsFromC(c: AionGpuOptions) api.GpuOptions {
    return .{
        .power = switch (c.power) {
            .AION_GPU_POWER_DEFAULT => .default,
            .AION_GPU_POWER_LOW => .low,
            .AION_GPU_POWER_HIGH => .high,
        },
        .backend = switch (c.backend) {
            .AION_GPU_BACKEND_ANY => .any,
            .AION_GPU_BACKEND_VULKAN => .vulkan,
            .AION_GPU_BACKEND_D3D12 => .d3d12,
            .AION_GPU_BACKEND_METAL => .metal,
            .AION_GPU_BACKEND_GL => .gl,
        },
        .adapter_index = if (c.adapter_index < 0) null else @as(usize, @intCast(c.adapter_index)),
    };
}

fn requireAligned(ptr: *const anyopaque, alignment: usize) bool {
    if (alignment <= 1) return true;
    const raw_addr: usize = @intFromPtr(ptr);
    return (raw_addr & (alignment - 1)) == 0;
}

fn copyStringToBuf(s: []const u8, buf: [*c]u8, cap: usize, out_len: ?*usize) void {
    if (out_len) |p| p.* = s.len;
    if (buf == null or cap == 0) return;

    const dst: [*c]u8 = buf;
    const n: usize = if (cap <= 1) 0 else @min(s.len, cap - 1);
    if (n != 0) {
        @memcpy(dst[0..n], s[0..n]);
    }
    dst[n] = 0;
}

fn getShapeSlice(rank: usize, shape_ptr: [*c]const usize) ?[]const usize {
    // Note: The current high-level Aion API does not allow rank-0 tensors.
    // Scalars are represented as shape {1}.
    if (shape_ptr == null) return null;
    return shape_ptr[0..rank];
}

// --- DLPack --------------------------------------------------------------------
// Host memory crosses the ABI as a DLPack `DLTensor` (include/dlpack/dlpack.h,
// v1.x, whose layout minor versions never change): borrowed, strided, in any
// dtype the core converts from. These mirror its C structs field for field.

pub const DLDevice = extern struct {
    device_type: i32,
    device_id: i32,
};

pub const DLDataType = extern struct {
    code: u8,
    bits: u8,
    lanes: u16,
};

pub const DLTensor = extern struct {
    data: ?*anyopaque,
    device: DLDevice,
    ndim: i32,
    dtype: DLDataType,
    shape: ?[*]const i64,
    strides: ?[*]const i64,
    byte_offset: u64,
};

pub const DLPackVersion = extern struct {
    major: u32,
    minor: u32,
};

/// A DLPack tensor together with its owner: whoever consumes it calls `deleter`
/// (when non-null) once the memory is no longer needed.
pub const DLManagedTensorVersioned = extern struct {
    version: DLPackVersion,
    manager_ctx: ?*anyopaque,
    deleter: ?*const fn (self: ?*DLManagedTensorVersioned) callconv(.c) void,
    flags: u64,
    dl_tensor: DLTensor,
};

// The layouts dlpack.h fixes for a 64-bit target: a drifted mirror fails the build.
comptime {
    if (@sizeOf(usize) == 8) {
        std.debug.assert(@sizeOf(DLDevice) == 8 and @sizeOf(DLDataType) == 4);
        std.debug.assert(@sizeOf(DLTensor) == 48 and @offsetOf(DLTensor, "ndim") == 16 and @offsetOf(DLTensor, "dtype") == 20 and @offsetOf(DLTensor, "byte_offset") == 40);
        std.debug.assert(@sizeOf(DLManagedTensorVersioned) == 80 and @offsetOf(DLManagedTensorVersioned, "flags") == 24 and @offsetOf(DLManagedTensorVersioned, "dl_tensor") == 32);
    }
}

/// The DLPack version these mirror; a consumer must refuse another major.
const dlpack_major: u32 = 1;
const dlpack_minor: u32 = 3;
const dlpack_flag_read_only: u64 = 1 << 0;

fn releaseManaged(ctx: *anyopaque) void {
    const m: *DLManagedTensorVersioned = @ptrCast(@alignCast(ctx));
    if (m.deleter) |deleter| deleter(m);
}

const kDLCPU: i32 = 1;
const kDLInt: u8 = 0;
const kDLFloat: u8 = 2;
const kDLBfloat: u8 = 4;

fn elemFromDL(t: DLDataType) ?api.HostElem {
    if (t.lanes != 1) return null;
    return switch (t.code) {
        kDLFloat => switch (t.bits) {
            64 => .f64,
            32 => .f32,
            16 => .f16,
            else => null,
        },
        kDLBfloat => if (t.bits == 16) .bf16 else null,
        kDLInt => switch (t.bits) {
            64 => .i64,
            32 => .i32,
            8 => .i8,
            else => null,
        },
        else => null,
    };
}

/// The DLPack type a scalar tensor dtype exports as; null for a quantized one.
fn dlTypeOf(dtype: types.DType) ?DLDataType {
    return switch (dtype) {
        .f32 => .{ .code = kDLFloat, .bits = 32, .lanes = 1 },
        .f16 => .{ .code = kDLFloat, .bits = 16, .lanes = 1 },
        .i32 => .{ .code = kDLInt, .bits = 32, .lanes = 1 },
        .i8 => .{ .code = kDLInt, .bits = 8, .lanes = 1 },
        .q8_0 => null,
    };
}

/// A DLPack export: the managed tensor handed out, the shared reference that keeps
/// its bytes valid, and the shape it points at, freed together by the deleter.
const Export = struct {
    managed: DLManagedTensorVersioned,
    bytes: api.Tensor.Shared,
    shape: [api.host_view_max_rank]i64,

    fn delete(m_opt: ?*DLManagedTensorVersioned) callconv(.c) void {
        const m = m_opt orelse return;
        const self: *Export = @fieldParentPtr("managed", m);
        self.bytes.release();
        library_allocator.destroy(self);
    }
};

/// Where a view's shape and strides live: a stack buffer for a view used during
/// the call, or an arena for one that outlives it.
const ViewDims = struct {
    shape: []usize,
    strides: []isize,
};

/// A CPU DLPack tensor as a host view (`api.HostView`, or `api.HostViewMut` for a
/// destination), its shape and strides copied into `dims`. Null for anything the
/// core cannot address.
fn viewFromDL(comptime V: type, dl_opt: ?*const DLTensor, dims: ViewDims) ?V {
    const dl = dl_opt orelse return null;
    if (dl.device.device_type != kDLCPU) return null;
    const elem = elemFromDL(dl.dtype) orelse return null;
    if (dl.ndim < 0 or @as(usize, @intCast(dl.ndim)) > dims.shape.len) return null;
    const rank: usize = @intCast(dl.ndim);
    for (0..rank) |i| {
        const d = (dl.shape orelse return null)[i];
        if (d < 0) return null;
        dims.shape[i] = @intCast(d);
    }
    const strides: ?[]const isize = if (dl.strides) |s| blk: {
        for (0..rank) |i| dims.strides[i] = @intCast(s[i]);
        break :blk dims.strides[0..rank];
    } else null;
    const base: V.Bytes = @ptrCast(dl.data orelse return null);
    const view: V = .{
        .data = base + @as(usize, @intCast(dl.byte_offset)),
        .elem = elem,
        .shape = dims.shape[0..rank],
        .strides = strides,
    };
    view.validate() catch return null;
    return view;
}

comptime {
    if (api.host_view_max_rank != 8) @compileError("aion.h promises AION_MAX_RANK 8");
}

/// Stack room for one call-scoped view's dims.
const ViewBuf = struct {
    shape: [api.host_view_max_rank]usize = undefined,
    strides: [api.host_view_max_rank]isize = undefined,

    fn dims(self: *ViewBuf) ViewDims {
        return .{ .shape = &self.shape, .strides = &self.strides };
    }
};

pub export fn aion_version_major() callconv(.c) u32 {
    return @intCast(version.major);
}

pub export fn aion_version_minor() callconv(.c) u32 {
    return @intCast(version.minor);
}

pub export fn aion_version_patch() callconv(.c) u32 {
    return @intCast(version.patch);
}

pub export fn aion_status_string(status: AionStatus) callconv(.c) [*c]const u8 {
    return switch (status) {
        .AION_OK => "AION_OK",
        .AION_INVALID_ARGUMENT => "AION_INVALID_ARGUMENT",
        .AION_OUT_OF_MEMORY => "AION_OUT_OF_MEMORY",
        .AION_UNSUPPORTED => "AION_UNSUPPORTED",
        .AION_INTERNAL_ERROR => "AION_INTERNAL_ERROR",
    };
}

pub const AionDiagnostic = extern struct {
    phase: u32,
    output_value: u32,
    code: [*c]const u8,
    code_len: usize,
    operation: [*c]const u8,
    operation_len: usize,
};

/// Detail for the calling thread's last failed call; not a call that clears it.
pub export fn aion_last_diagnostic(out_opt: ?*AionDiagnostic) callconv(.c) AionStatus {
    const out = out_opt orelse return .AION_INVALID_ARGUMENT;
    const d = diagnostic.current();
    out.* = .{ .phase = @backingInt(d.phase), .output_value = d.output, .code = d.code.ptr, .code_len = d.code.len, .operation = d.operation.ptr, .operation_len = d.operation.len };
    return .AION_OK;
}

/// The calling thread's last failed call's message; not a call that clears it.
pub export fn aion_last_error_message(buf: [*c]u8, cap: usize, out_len: ?*usize) callconv(.c) AionStatus {
    copyStringToBuf(last_err_buf[0..last_err_len], buf, cap, out_len);
    return .AION_OK;
}

pub export fn aion_context_create_cpu(thread_count: usize, lanes: usize, out_ctx: ?*?*AionContext) callconv(.c) AionStatus {
    beginCall("context_create_cpu");
    return endCall(contextCreateCpu(thread_count, lanes, out_ctx));
}

fn contextCreateCpu(thread_count: usize, lanes: usize, out_ctx: ?*?*AionContext) AionStatus {
    if (out_ctx == null) return .AION_INVALID_ARGUMENT;
    out_ctx.?.* = null;
    if (thread_count == 0 or lanes == 0) return fail(.AION_INVALID_ARGUMENT, "thread_count and lanes must be at least 1, not {d} and {d}", .{ thread_count, lanes });

    const ctx_ptr: *AionContext = library_allocator.create(AionContext) catch return .AION_OUT_OF_MEMORY;
    ctx_ptr.* = AionContext.init(thread_count, lanes, &.{}) catch |e| {
        library_allocator.destroy(ctx_ptr);
        setLastError(e);
        return mapError(e);
    };

    out_ctx.?.* = ctx_ptr;
    return .AION_OK;
}

// -----------------------------------------------------------------------------
// GPU runtime (see "GPU runtime" in include/aion.h)
// -----------------------------------------------------------------------------

fn gpuRuntimeFail(err: anyerror) AionStatus {
    return switch (err) {
        error.RuntimeConflict => fail(.AION_INVALID_ARGUMENT, "the GPU runtime was already chosen the other way: call aion_gpu_use_linked or aion_gpu_load, not both", .{}),
        error.LoadFailed => fail(.AION_UNSUPPORTED, "cannot open it as wgpu-native, or it lacks a function aion calls", .{}),
        error.NoRuntime => fail(.AION_UNSUPPORTED, "no GPU runtime: call aion_gpu_use_linked or aion_gpu_load first", .{}),
        else => fail(.AION_INTERNAL_ERROR, "{s}", .{@errorName(err)}),
    };
}

pub export fn aion_gpu_load(path: ?[*:0]const u8) callconv(.c) AionStatus {
    beginCall("gpu_load");
    return endCall(gpuLoad(path));
}

fn gpuLoad(path: ?[*:0]const u8) AionStatus {
    if (!enable_gpu) return fail(.AION_UNSUPPORTED, "aion was built without the GPU backend (-Dgpu=false)", .{});
    const p = path orelse return .AION_INVALID_ARGUMENT;
    const slice = std.mem.span(p);
    if (slice.len == 0) return fail(.AION_INVALID_ARGUMENT, "an empty path", .{});
    wgpu.load(slice) catch |e| return gpuRuntimeFail(e);
    return .AION_OK;
}

pub export fn aion_gpu_adapters(out: [*c]AionGpuAdapterInfo, cap: usize, out_count: ?*usize) callconv(.c) AionStatus {
    beginCall("gpu_adapters");
    return endCall(gpuAdapters(out, cap, out_count));
}

fn gpuAdapters(out: [*c]AionGpuAdapterInfo, cap: usize, out_count: ?*usize) AionStatus {
    const count = out_count orelse return .AION_INVALID_ARGUMENT;
    count.* = 0;
    if (cap != 0 and out == null) return .AION_INVALID_ARGUMENT;
    if (!enable_gpu) return fail(.AION_UNSUPPORTED, "aion was built without the GPU backend (-Dgpu=false)", .{});
    var descs: [wgpu.max_adapters]wgpu.AdapterDesc = undefined;
    const n = wgpu.enumerateAdapters(&descs) catch |e| return gpuRuntimeFail(e);
    for (descs[0..@min(n, cap)], 0..) |d, i| out[i] = adapterInfoToC(&d);
    count.* = n;
    return .AION_OK;
}

fn adapterInfoToC(d: *const wgpu.AdapterDesc) AionGpuAdapterInfo {
    const c = wgpu.c;
    var info: AionGpuAdapterInfo = .{
        .name = @splat(0),
        .vendor_id = d.vendor_id,
        .backend = switch (d.backend) {
            c.WGPUBackendType_Vulkan => .AION_GPU_BACKEND_VULKAN,
            c.WGPUBackendType_D3D12 => .AION_GPU_BACKEND_D3D12,
            c.WGPUBackendType_Metal => .AION_GPU_BACKEND_METAL,
            c.WGPUBackendType_OpenGL, c.WGPUBackendType_OpenGLES => .AION_GPU_BACKEND_GL,
            else => .AION_GPU_BACKEND_ANY,
        },
        .kind = switch (d.kind) {
            c.WGPUAdapterType_DiscreteGPU => .AION_GPU_ADAPTER_DISCRETE,
            c.WGPUAdapterType_IntegratedGPU => .AION_GPU_ADAPTER_INTEGRATED,
            c.WGPUAdapterType_CPU => .AION_GPU_ADAPTER_CPU,
            else => .AION_GPU_ADAPTER_UNKNOWN,
        },
        .supported = @intFromBool(d.supported),
    };
    const name = d.nameSlice();
    const len = @min(name.len, info.name.len - 1);
    @memcpy(info.name[0..len], name[0..len]);
    return info;
}

/// Not in aion.h: the entry the archive's `aion_wgpu_linked` object calls from
/// `aion_gpu_use_linked` (see backend/gpu/wgpu_linked.zig) to hand over its table.
pub export fn aion_gpu_install_linked(table: ?*const anyopaque) callconv(.c) AionStatus {
    beginCall("gpu_use_linked");
    return endCall(gpuInstallLinked(table));
}

fn gpuInstallLinked(table: ?*const anyopaque) AionStatus {
    if (!enable_gpu) return fail(.AION_UNSUPPORTED, "aion was built without the GPU backend (-Dgpu=false)", .{});
    const t: *const wgpu.Procs = @ptrCast(@alignCast(table orelse return .AION_INVALID_ARGUMENT));
    wgpu.installLinked(t) catch |e| return gpuRuntimeFail(e);
    return .AION_OK;
}

/// Maximum number of GPUs accepted by `aion_context_create` in one call.
const MAX_GPUS: usize = 16;

pub export fn aion_context_create(
    thread_count: usize,
    lanes: usize,
    gpus_ptr: [*c]const AionGpuOptions,
    gpu_count: usize,
    out_ctx: ?*?*AionContext,
) callconv(.c) AionStatus {
    beginCall("context_create");
    return endCall(contextCreate(thread_count, lanes, gpus_ptr, gpu_count, out_ctx));
}

fn contextCreate(
    thread_count: usize,
    lanes: usize,
    gpus_ptr: [*c]const AionGpuOptions,
    gpu_count: usize,
    out_ctx: ?*?*AionContext,
) AionStatus {
    if (out_ctx == null) return .AION_INVALID_ARGUMENT;
    out_ctx.?.* = null;
    if (thread_count == 0 or lanes == 0) return fail(.AION_INVALID_ARGUMENT, "thread_count and lanes must be at least 1, not {d} and {d}", .{ thread_count, lanes });
    if (gpu_count > MAX_GPUS) return fail(.AION_INVALID_ARGUMENT, "at most {d} GPUs, not {d}", .{ MAX_GPUS, gpu_count });
    if (gpu_count != 0 and gpus_ptr == null) return .AION_INVALID_ARGUMENT;

    var gpu_buf: [MAX_GPUS]api.GpuOptions = undefined;
    var i: usize = 0;
    while (i < gpu_count) : (i += 1) {
        gpu_buf[i] = gpuOptionsFromC(gpus_ptr[i]);
    }
    const gpus: []const api.GpuOptions = gpu_buf[0..gpu_count];

    const ctx_ptr: *AionContext = library_allocator.create(AionContext) catch return .AION_OUT_OF_MEMORY;
    ctx_ptr.* = AionContext.init(thread_count, lanes, gpus) catch |e| {
        library_allocator.destroy(ctx_ptr);
        if (e == error.NoRuntime) return gpuRuntimeFail(e);
        setLastError(e);
        return mapError(e);
    };

    out_ctx.?.* = ctx_ptr;
    return .AION_OK;
}

pub export fn aion_context_destroy(ctx_opt: ?*AionContext) callconv(.c) void {
    const ctx: *AionContext = ctx_opt orelse return;
    ctx.deinit();
    library_allocator.destroy(ctx);
}

pub export fn aion_tensor_destroy(t_opt: ?*AionTensor) callconv(.c) void {
    const t: *AionTensor = t_opt orelse return;
    const owner = t.owner;
    owner.enter();
    defer owner.leave();
    // A handle is one hold; the storage goes with the last (see `Tensor.release`).
    t.tensor.release();
    library_allocator.destroy(t);
}

pub export fn aion_tensor_dtype(t_opt: ?*const AionTensor) callconv(.c) AionDType {
    const t: *const AionTensor = t_opt orelse return .AION_DTYPE_F32;
    return dtypeToC(t.tensor.getDType());
}

pub export fn aion_tensor_rank(t_opt: ?*const AionTensor) callconv(.c) usize {
    const t: *const AionTensor = t_opt orelse return 0;
    return t.tensor.getShape().len;
}

pub export fn aion_tensor_shape(t_opt: ?*const AionTensor, out_dims: [*c]usize, out_rank: usize) callconv(.c) AionStatus {
    beginCall("tensor_shape");
    return endCall(tensorShape(t_opt, out_dims, out_rank));
}

fn tensorShape(t_opt: ?*const AionTensor, out_dims: [*c]usize, out_rank: usize) AionStatus {
    const t: *const AionTensor = t_opt orelse return .AION_INVALID_ARGUMENT;
    const shape: []const usize = t.tensor.getShape();
    if (out_rank != shape.len) return fail(.AION_INVALID_ARGUMENT, "out_rank {d}, but the rank is {d}", .{ out_rank, shape.len });
    if (out_dims == null) return .AION_INVALID_ARGUMENT;
    @memcpy(out_dims[0..out_rank], shape);
    return .AION_OK;
}

/// Copy the tensor out into host memory `dst` of its shape, converting to `dst`'s
/// element type (floats among floats, integers among integers when they fit).
pub export fn aion_tensor_read(t_opt: ?*const AionTensor, dst: ?*const DLTensor) callconv(.c) AionStatus {
    beginCall("tensor_read");
    return endCall(tensorRead(t_opt, dst));
}

fn tensorRead(t_opt: ?*const AionTensor, dst: ?*const DLTensor) AionStatus {
    const t: *const AionTensor = t_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = t.owner;
    owner.enter();
    defer owner.leave();
    var buf: ViewBuf = .{};
    const view = viewFromDL(api.HostViewMut, dst, buf.dims()) orelse return .AION_INVALID_ARGUMENT;
    t.tensor.readView(library_allocator, view) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    return .AION_OK;
}

/// Export a host tensor as DLPack, without copying: the export shares the tensor's
/// bytes and keeps them valid and unchanged until its deleter runs (see aion.h).
pub export fn aion_tensor_to_dlpack(t_opt: ?*const AionTensor, out: ?*?*DLManagedTensorVersioned) callconv(.c) AionStatus {
    beginCall("tensor_to_dlpack");
    return endCall(tensorToDlpack(t_opt, out));
}

fn tensorToDlpack(t_opt: ?*const AionTensor, out: ?*?*DLManagedTensorVersioned) AionStatus {
    const t: *const AionTensor = t_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = t.owner;
    owner.enter();
    defer owner.leave();
    const dst = out orelse return .AION_INVALID_ARGUMENT;
    dst.* = null;
    const dl_type = dlTypeOf(t.tensor.dtype) orelse return .AION_UNSUPPORTED;
    const shape = t.tensor.shape;
    if (shape.len > api.host_view_max_rank) return fail(.AION_UNSUPPORTED, "rank {d}, above the {d} a host view supports", .{ shape.len, api.host_view_max_rank });
    const bytes = t.tensor.share() catch |e| {
        setLastError(e);
        return mapError(e);
    };
    const ex = library_allocator.create(Export) catch {
        bytes.release();
        return .AION_OUT_OF_MEMORY;
    };
    ex.bytes = bytes;
    for (shape, 0..) |d, i| ex.shape[i] = @intCast(d);
    ex.managed = .{
        .version = .{ .major = dlpack_major, .minor = dlpack_minor },
        .manager_ctx = null,
        .deleter = Export.delete,
        .flags = dlpack_flag_read_only,
        .dl_tensor = .{
            .data = @constCast(bytes.bytes.ptr),
            .device = .{ .device_type = kDLCPU, .device_id = 0 },
            .ndim = @intCast(shape.len),
            .dtype = dl_type,
            .shape = &ex.shape,
            .strides = null,
            .byte_offset = 0,
        },
    };
    dst.* = &ex.managed;
    return .AION_OK;
}

fn loadModelImpl(
    ctx_opt: ?*AionContext,
    path: ?[*:0]const u8,
    absolute: bool,
    opts: api.LoadModelOptions,
    out_model: ?*?*AionModel,
) AionStatus {
    const ctx: *AionContext = ctx_opt orelse return .AION_INVALID_ARGUMENT;
    ctx.enter();
    defer ctx.leave();

    if (out_model == null) return .AION_INVALID_ARGUMENT;
    out_model.?.* = null;
    if (path == null) return .AION_INVALID_ARGUMENT;

    const p: []const u8 = std.mem.span(path.?);
    const model: api.Model = (if (absolute)
        ctx.ctx.loadModelPathAbsolute(p, opts)
    else
        ctx.ctx.loadModelPath(p, opts)) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    return newModelHandle(ctx, model, out_model.?);
}

/// Load options. Zero-init (or a NULL pointer) means defaults: CPU, auto-init
/// inputs, auto positions, no cache auto-sizing. `cache_capacity_tokens > 0`
/// sizes every role-declared sequence cache with a free capacity symbol;
/// `cache_growable != 0` additionally starts those caches small
/// (`cache_initial_capacity_tokens`, 0 = default 8) and grows them on demand
/// (growth factor `cache_growth_numerator/denominator`, 0/0 = default 3/2).
pub const AionLoadModelOptions = extern struct {
    device_kind: u32 = 0, // AionDeviceKind
    device_index: u32 = 0,
    auto_init_inputs: u8 = 1,
    auto_positions: u8 = 1,
    _pad: [6]u8 = @splat(0),
    cache_capacity_tokens: u64 = 0,
    cache_growable: u8 = 0,
    _pad1: [7]u8 = @splat(0),
    cache_initial_capacity_tokens: u64 = 0,
    cache_growth_numerator: u64 = 0,
    cache_growth_denominator: u64 = 0,
    plan_cache_budget_bytes: u64 = 0,
};

fn loadOptionsFromC(c_opts: ?*const AionLoadModelOptions) ?api.LoadModelOptions {
    const c = c_opts orelse return api.LoadModelOptions{};
    const kind = std.enums.fromInt(AionDeviceKind, c.device_kind) orelse return null;
    var opts: api.LoadModelOptions = .{
        .device = deviceFromC(kind, c.device_index),
        .auto_init_inputs = c.auto_init_inputs != 0,
        .auto_positions = c.auto_positions != 0,
    };
    if (c.cache_capacity_tokens > 0) {
        opts.cache.capacity_tokens = @intCast(c.cache_capacity_tokens);
        if (c.cache_growable != 0) {
            var growth: api.CacheGrowth = .{};
            if (c.cache_initial_capacity_tokens > 0) growth.initial_capacity_tokens = @intCast(c.cache_initial_capacity_tokens);
            if (c.cache_growth_numerator > 0 and c.cache_growth_denominator > 0) {
                growth.growth_numerator = @intCast(c.cache_growth_numerator);
                growth.growth_denominator = @intCast(c.cache_growth_denominator);
            }
            opts.cache.growable = growth;
        }
    }
    if (c.plan_cache_budget_bytes > 0) opts.plan_cache_budget_bytes = @intCast(c.plan_cache_budget_bytes);
    return opts;
}

pub export fn aion_model_load_path(
    ctx_opt: ?*AionContext,
    path: ?[*:0]const u8,
    opts_opt: ?*const AionLoadModelOptions,
    out_model: ?*?*AionModel,
) callconv(.c) AionStatus {
    beginCall("model_load_path");
    return endCall(modelLoadPath(ctx_opt, path, opts_opt, out_model));
}

fn modelLoadPath(
    ctx_opt: ?*AionContext,
    path: ?[*:0]const u8,
    opts_opt: ?*const AionLoadModelOptions,
    out_model: ?*?*AionModel,
) AionStatus {
    const opts = loadOptionsFromC(opts_opt) orelse return .AION_INVALID_ARGUMENT;
    return loadModelImpl(ctx_opt, path, false, opts, out_model);
}

pub export fn aion_model_load_path_absolute(
    ctx_opt: ?*AionContext,
    path: ?[*:0]const u8,
    opts_opt: ?*const AionLoadModelOptions,
    out_model: ?*?*AionModel,
) callconv(.c) AionStatus {
    beginCall("model_load_path_absolute");
    return endCall(modelLoadPathAbsolute(ctx_opt, path, opts_opt, out_model));
}

fn modelLoadPathAbsolute(
    ctx_opt: ?*AionContext,
    path: ?[*:0]const u8,
    opts_opt: ?*const AionLoadModelOptions,
    out_model: ?*?*AionModel,
) AionStatus {
    const opts = loadOptionsFromC(opts_opt) orelse return .AION_INVALID_ARGUMENT;
    return loadModelImpl(ctx_opt, path, true, opts, out_model);
}

/// Load the package in `bytes`, used in place where it can be. `release(owner)` runs
/// exactly once whatever comes of the call; without one the bytes outlive the model.
pub export fn aion_model_load_bytes(
    ctx_opt: ?*AionContext,
    bytes: ?[*]const u8,
    len: usize,
    release: ?api.Release,
    owner: ?*anyopaque,
    opts_opt: ?*const AionLoadModelOptions,
    out_model: ?*?*AionModel,
) callconv(.c) AionStatus {
    beginCall("model_load_bytes");
    return endCall(modelLoadBytes(ctx_opt, bytes, len, release orelse keepBytes, owner, opts_opt, out_model));
}

fn keepBytes(_: ?*anyopaque) callconv(.c) void {}

fn modelLoadBytes(
    ctx_opt: ?*AionContext,
    bytes: ?[*]const u8,
    len: usize,
    release: api.Release,
    owner: ?*anyopaque,
    opts_opt: ?*const AionLoadModelOptions,
    out_model: ?*?*AionModel,
) AionStatus {
    if (out_model) |out| out.* = null;
    if (ctx_opt == null or bytes == null or out_model == null) {
        release(owner);
        return .AION_INVALID_ARGUMENT;
    }
    const opts = loadOptionsFromC(opts_opt) orelse {
        release(owner);
        return .AION_INVALID_ARGUMENT;
    };
    const ctx = ctx_opt.?;
    ctx.enter();
    defer ctx.leave();
    const model = ctx.ctx.loadModelBytes(bytes.?[0..len], owner, release, opts) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    return newModelHandle(ctx, model, out_model.?);
}

/// Drop the caller's reference. The model goes once its sessions are gone too.
pub export fn aion_model_destroy(m_opt: ?*AionModel) callconv(.c) void {
    const m: *AionModel = m_opt orelse return;
    const owner = m.owner;
    owner.enter();
    defer owner.leave();
    m.release();
}

pub export fn aion_model_input_count(m_opt: ?*const AionModel) callconv(.c) usize {
    const m: *const AionModel = m_opt orelse return 0;
    return m.model.inputNames().len;
}

pub export fn aion_model_output_count(m_opt: ?*const AionModel) callconv(.c) usize {
    const m: *const AionModel = m_opt orelse return 0;
    return m.model.outputNames().len;
}

pub export fn aion_model_input_name(
    m_opt: ?*const AionModel,
    index: usize,
    buf: [*c]u8,
    cap: usize,
    out_len: ?*usize,
) callconv(.c) AionStatus {
    beginCall("model_input_name");
    return endCall(modelInputName(m_opt, index, buf, cap, out_len));
}

fn modelInputName(
    m_opt: ?*const AionModel,
    index: usize,
    buf: [*c]u8,
    cap: usize,
    out_len: ?*usize,
) AionStatus {
    const m: *const AionModel = m_opt orelse return .AION_INVALID_ARGUMENT;
    const sigs = m.model.inputNames();
    if (index >= sigs.len) return fail(.AION_INVALID_ARGUMENT, "index {d}, but there are {d}", .{ index, sigs.len });
    copyStringToBuf(sigs[index].name, buf, cap, out_len);
    return .AION_OK;
}

pub export fn aion_model_output_name(
    m_opt: ?*const AionModel,
    index: usize,
    buf: [*c]u8,
    cap: usize,
    out_len: ?*usize,
) callconv(.c) AionStatus {
    beginCall("model_output_name");
    return endCall(modelOutputName(m_opt, index, buf, cap, out_len));
}

fn modelOutputName(
    m_opt: ?*const AionModel,
    index: usize,
    buf: [*c]u8,
    cap: usize,
    out_len: ?*usize,
) AionStatus {
    const m: *const AionModel = m_opt orelse return .AION_INVALID_ARGUMENT;
    const sigs = m.model.outputNames();
    if (index >= sigs.len) return fail(.AION_INVALID_ARGUMENT, "index {d}, but there are {d}", .{ index, sigs.len });
    copyStringToBuf(sigs[index].name, buf, cap, out_len);
    return .AION_OK;
}

pub export fn aion_model_input_dtype(m_opt: ?*const AionModel, index: usize, out_dtype: ?*AionDType) callconv(.c) AionStatus {
    beginCall("model_input_dtype");
    return endCall(modelInputDtype(m_opt, index, out_dtype));
}

fn modelInputDtype(m_opt: ?*const AionModel, index: usize, out_dtype: ?*AionDType) AionStatus {
    const m: *const AionModel = m_opt orelse return .AION_INVALID_ARGUMENT;
    if (out_dtype == null) return .AION_INVALID_ARGUMENT;
    const sigs = m.model.inputNames();
    if (index >= sigs.len) return fail(.AION_INVALID_ARGUMENT, "index {d}, but there are {d}", .{ index, sigs.len });
    out_dtype.?.* = dtypeToC(sigs[index].dtype);
    return .AION_OK;
}

pub export fn aion_model_input_rank(m_opt: ?*const AionModel, index: usize, out_rank: ?*usize) callconv(.c) AionStatus {
    beginCall("model_input_rank");
    return endCall(modelInputRank(m_opt, index, out_rank));
}

fn modelInputRank(m_opt: ?*const AionModel, index: usize, out_rank: ?*usize) AionStatus {
    const m: *const AionModel = m_opt orelse return .AION_INVALID_ARGUMENT;
    if (out_rank == null) return .AION_INVALID_ARGUMENT;
    const sigs = m.model.inputNames();
    if (index >= sigs.len) return fail(.AION_INVALID_ARGUMENT, "index {d}, but there are {d}", .{ index, sigs.len });
    out_rank.?.* = sigs[index].dims.len;
    return .AION_OK;
}

/// The lengths of an input's axes. A free one's size is 0: a run gives it one.
pub export fn aion_model_input_dims(m_opt: ?*const AionModel, index: usize, out_dims: [*c]AionDim, out_rank: usize) callconv(.c) AionStatus {
    beginCall("model_input_dims");
    const m: *const AionModel = m_opt orelse return endCall(.AION_INVALID_ARGUMENT);
    return endCall(modelDims(m.model.inputNames(), index, out_dims, out_rank));
}

/// The lengths of an output's axes, a free one as a formula over the inputs'.
pub export fn aion_model_output_dims(m_opt: ?*const AionModel, index: usize, out_dims: [*c]AionDim, out_rank: usize) callconv(.c) AionStatus {
    beginCall("model_output_dims");
    const m: *const AionModel = m_opt orelse return endCall(.AION_INVALID_ARGUMENT);
    return endCall(modelDims(m.model.outputNames(), index, out_dims, out_rank));
}

fn modelDims(sigs: []const api.SignatureInfo, index: usize, out_dims: [*c]AionDim, out_rank: usize) AionStatus {
    if (out_dims == null) return .AION_INVALID_ARGUMENT;
    if (index >= sigs.len) return fail(.AION_INVALID_ARGUMENT, "index {d}, but there are {d}", .{ index, sigs.len });
    const dims = sigs[index].dims;
    if (out_rank != dims.len) return fail(.AION_INVALID_ARGUMENT, "out_rank {d}, but the rank is {d}", .{ out_rank, dims.len });
    for (dims, out_dims[0..out_rank]) |d, *out| {
        out.* = .of(d);
        if (d.formula != null) out.size = 0;
    }
    return .AION_OK;
}

pub export fn aion_model_dim_text(m_opt: ?*const AionModel, dim: AionDim, buf: [*c]u8, cap: usize, out_len: ?*usize) callconv(.c) AionStatus {
    beginCall("model_dim_text");
    const m: *const AionModel = m_opt orelse return endCall(.AION_INVALID_ARGUMENT);
    return endCall(dimText(&m.model, dim, buf, cap, out_len));
}

pub export fn aion_model_output_dtype(m_opt: ?*const AionModel, index: usize, out_dtype: ?*AionDType) callconv(.c) AionStatus {
    beginCall("model_output_dtype");
    return endCall(modelOutputDtype(m_opt, index, out_dtype));
}

fn modelOutputDtype(m_opt: ?*const AionModel, index: usize, out_dtype: ?*AionDType) AionStatus {
    const m: *const AionModel = m_opt orelse return .AION_INVALID_ARGUMENT;
    if (out_dtype == null) return .AION_INVALID_ARGUMENT;
    const sigs = m.model.outputNames();
    if (index >= sigs.len) return fail(.AION_INVALID_ARGUMENT, "index {d}, but there are {d}", .{ index, sigs.len });
    out_dtype.?.* = dtypeToC(sigs[index].dtype);
    return .AION_OK;
}

pub export fn aion_model_output_rank(m_opt: ?*const AionModel, index: usize, out_rank: ?*usize) callconv(.c) AionStatus {
    beginCall("model_output_rank");
    return endCall(modelOutputRank(m_opt, index, out_rank));
}

fn modelOutputRank(m_opt: ?*const AionModel, index: usize, out_rank: ?*usize) AionStatus {
    const m: *const AionModel = m_opt orelse return .AION_INVALID_ARGUMENT;
    if (out_rank == null) return .AION_INVALID_ARGUMENT;
    const sigs = m.model.outputNames();
    if (index >= sigs.len) return fail(.AION_INVALID_ARGUMENT, "index {d}, but there are {d}", .{ index, sigs.len });
    out_rank.?.* = sigs[index].dims.len;
    return .AION_OK;
}

/// Whether output `index` is io-aliased recurrent state (a carry the runtime
/// writes back into its input slot on every run). Lets bindings skip copying
/// such outputs out by default.
pub export fn aion_model_output_is_state(
    m_opt: ?*const AionModel,
    index: usize,
    out_is_state: ?*u8,
) callconv(.c) AionStatus {
    beginCall("model_output_is_state");
    return endCall(modelOutputIsState(m_opt, index, out_is_state));
}

fn modelOutputIsState(
    m_opt: ?*const AionModel,
    index: usize,
    out_is_state: ?*u8,
) AionStatus {
    const m: *const AionModel = m_opt orelse return .AION_INVALID_ARGUMENT;
    if (out_is_state == null) return .AION_INVALID_ARGUMENT;
    if (index >= m.model.outputNames().len) return fail(.AION_INVALID_ARGUMENT, "index {d}, but there are {d}", .{ index, m.model.outputNames().len });
    out_is_state.?.* = @intFromBool(m.model.outputIsAliasedState(index));
    return .AION_OK;
}

pub export fn aion_session_create(m_opt: ?*AionModel, out_session: ?*?*AionSession) callconv(.c) AionStatus {
    beginCall("session_create");
    return endCall(sessionCreate(m_opt, out_session));
}

fn sessionCreate(m_opt: ?*AionModel, out_session: ?*?*AionSession) AionStatus {
    const m: *AionModel = m_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = m.owner;
    owner.enter();
    defer owner.leave();
    if (out_session == null) return .AION_INVALID_ARGUMENT;
    out_session.?.* = null;

    const handle: *AionSession = library_allocator.create(AionSession) catch {
        setLastError(error.OutOfMemory);
        return .AION_OUT_OF_MEMORY;
    };
    const session = m.model.createSession() catch |e| {
        library_allocator.destroy(handle);
        setLastError(e);
        return mapError(e);
    };
    m.retain();
    handle.* = .{ .model = m, .session = session };
    out_session.?.* = handle;
    return .AION_OK;
}

pub export fn aion_session_destroy(s_opt: ?*AionSession) callconv(.c) void {
    const s: *AionSession = s_opt orelse return;
    const owner = s.model.owner;
    owner.enter();
    defer owner.leave();
    const m = s.model;
    s.session.deinit();
    library_allocator.destroy(s);
    m.release();
}

/// One input a run is given: a name and a view of the caller's host memory.
pub const AionInput = extern struct {
    name: [*c]const u8,
    view: DLTensor,
};

/// Views of up to this many inputs convert on the stack; more take one allocation.
const stack_inputs = 16;

pub export fn aion_session_run(s_opt: ?*AionSession, inputs: [*c]const AionInput, input_count: usize) callconv(.c) AionStatus {
    beginCall("session_run");
    return endCall(sessionRun(s_opt, inputs, input_count));
}

fn sessionRun(s_opt: ?*AionSession, inputs: [*c]const AionInput, input_count: usize) AionStatus {
    const s: *AionSession = s_opt orelse return .AION_INVALID_ARGUMENT;
    if (input_count != 0 and inputs == null) return fail(.AION_INVALID_ARGUMENT, "{d} inputs but no array", .{input_count});
    const owner = s.model.owner;
    owner.enter();
    defer owner.leave();

    var stack_list: [stack_inputs]api.Input = undefined;
    var stack_bufs: [stack_inputs]ViewBuf = undefined;
    const heap = input_count > stack_inputs;
    const list: []api.Input = if (heap) library_allocator.alloc(api.Input, input_count) catch return .AION_OUT_OF_MEMORY else stack_list[0..input_count];
    defer if (heap) library_allocator.free(list);
    const bufs: []ViewBuf = if (heap) library_allocator.alloc(ViewBuf, input_count) catch return .AION_OUT_OF_MEMORY else stack_bufs[0..input_count];
    defer if (heap) library_allocator.free(bufs);

    for (list, bufs, 0..) |*item, *buf, k| {
        const in = inputs[k];
        const name: []const u8 = std.mem.span(in.name orelse return fail(.AION_INVALID_ARGUMENT, "input {d} has no name", .{k}));
        buf.* = .{};
        const view = viewFromDL(api.HostView, &in.view, buf.dims()) orelse
            return fail(.AION_INVALID_ARGUMENT, "input \"{s}\": not a host view aion reads (on the CPU, one lane, a known element type, a valid shape)", .{name});
        item.* = .{ .name = name, .value = .{ .view = view } };
    }
    s.session.runUnlocking(list, &owner.lock) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    return .AION_OK;
}

/// Set the value a state input starts the next run from (see aion.h).
pub export fn aion_session_set_state(s_opt: ?*AionSession, name: ?[*:0]const u8, value: ?*const DLTensor) callconv(.c) AionStatus {
    beginCall("session_set_state");
    return endCall(sessionSetState(s_opt, name, value));
}

fn sessionSetState(s_opt: ?*AionSession, name_opt: ?[*:0]const u8, value: ?*const DLTensor) AionStatus {
    const s: *AionSession = s_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = s.model.owner;
    owner.enter();
    defer owner.leave();
    const name: []const u8 = std.mem.span(name_opt orelse return .AION_INVALID_ARGUMENT);
    var buf: ViewBuf = .{};
    const view = viewFromDL(api.HostView, value, buf.dims()) orelse
        return fail(.AION_INVALID_ARGUMENT, "\"{s}\": not a host view aion reads (on the CPU, one lane, a known element type, a valid shape)", .{name});
    s.session.setState(name, .{ .view = view }) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    return .AION_OK;
}

/// Tokens consumed so far by position auto-management (0 when disabled).
pub export fn aion_session_position(s_opt: ?*const AionSession, out_tokens: ?*u64) callconv(.c) AionStatus {
    beginCall("session_position");
    return endCall(sessionPosition(s_opt, out_tokens));
}

fn sessionPosition(s_opt: ?*const AionSession, out_tokens: ?*u64) AionStatus {
    const s: *const AionSession = s_opt orelse return .AION_INVALID_ARGUMENT;
    if (out_tokens == null) return .AION_INVALID_ARGUMENT;
    out_tokens.?.* = s.session.currentPosition();
    return .AION_OK;
}

/// Overwrite the auto-tracked position (session restore / rollback).
pub export fn aion_session_set_position(s_opt: ?*AionSession, tokens: u64) callconv(.c) AionStatus {
    beginCall("session_set_position");
    return endCall(sessionSetPosition(s_opt, tokens));
}

fn sessionSetPosition(s_opt: ?*AionSession, tokens: u64) AionStatus {
    const s: *AionSession = s_opt orelse return .AION_INVALID_ARGUMENT;
    s.session.setPosition(tokens);
    return .AION_OK;
}

pub export fn aion_session_reset_state(s_opt: ?*AionSession) callconv(.c) AionStatus {
    beginCall("session_reset_state");
    return endCall(sessionResetState(s_opt));
}

fn sessionResetState(s_opt: ?*AionSession) AionStatus {
    const s: *AionSession = s_opt orelse return .AION_INVALID_ARGUMENT;

    s.session.resetState() catch |e| {
        setLastError(e);
        return mapError(e);
    };
    return .AION_OK;
}

/// Declare a sequence-cache policy for an io-aliased recurrent-state input by
/// name. `kind`: 0 = none (fixed), 1 = growable, 2 = rolling. Growable uses
/// `initial_capacity_tokens` / `growth_numerator` / `growth_denominator` /
/// `max_capacity_tokens`; rolling uses `retained_history_tokens`. Unused fields
/// are ignored per kind.
pub export fn aion_session_set_state_input_policy(
    s_opt: ?*AionSession,
    name: ?[*:0]const u8,
    kind: u32,
    initial_capacity_tokens: u64,
    growth_numerator: u64,
    growth_denominator: u64,
    max_capacity_tokens: u64,
    retained_history_tokens: u64,
) callconv(.c) AionStatus {
    beginCall("session_set_state_input_policy");
    return endCall(sessionSetStateInputPolicy(s_opt, name, kind, initial_capacity_tokens, growth_numerator, growth_denominator, max_capacity_tokens, retained_history_tokens));
}

fn sessionSetStateInputPolicy(
    s_opt: ?*AionSession,
    name: ?[*:0]const u8,
    kind: u32,
    initial_capacity_tokens: u64,
    growth_numerator: u64,
    growth_denominator: u64,
    max_capacity_tokens: u64,
    retained_history_tokens: u64,
) AionStatus {
    const s: *AionSession = s_opt orelse return .AION_INVALID_ARGUMENT;
    if (name == null) return .AION_INVALID_ARGUMENT;
    const n: []const u8 = std.mem.span(name.?);

    const policy: api.SequenceCachePolicy = switch (kind) {
        1 => .{ .growable = .{
            .initial_capacity_tokens = @intCast(initial_capacity_tokens),
            .growth_numerator = @intCast(growth_numerator),
            .growth_denominator = @intCast(growth_denominator),
            .max_capacity_tokens = @intCast(max_capacity_tokens),
        } },
        2 => .{ .rolling = .{ .history_tokens = @intCast(retained_history_tokens) } },
        else => .{ .none = {} },
    };
    s.session.setStateInputPolicy(n, policy) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    return .AION_OK;
}

pub export fn aion_session_output_tensor(
    s_opt: ?*AionSession,
    name: ?[*:0]const u8,
    out_tensor: ?*?*AionTensor,
) callconv(.c) AionStatus {
    beginCall("session_output_tensor");
    return endCall(sessionOutputTensor(s_opt, name, out_tensor));
}

fn sessionOutputTensor(
    s_opt: ?*AionSession,
    name: ?[*:0]const u8,
    out_tensor: ?*?*AionTensor,
) AionStatus {
    const s: *AionSession = s_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = s.model.owner;
    owner.enter();
    defer owner.leave();
    const ctx: *AionContext = s.model.owner;

    if (out_tensor == null) return .AION_INVALID_ARGUMENT;
    out_tensor.?.* = null;
    if (name == null) return .AION_INVALID_ARGUMENT;

    const n: []const u8 = std.mem.span(name.?);
    const t: api.Tensor = s.session.outputTensorUnlocking(n, &ctx.lock) catch |e| {
        setLastError(e);
        return mapError(e);
    };

    const handle: *AionTensor = library_allocator.create(AionTensor) catch {
        setLastError(error.OutOfMemory);
        return .AION_OUT_OF_MEMORY;
    };
    // The handle holds what it names, as every handle does (see `aion_tensor_destroy`).
    t.hold();
    handle.* = .{ .owner = ctx, .tensor = t };
    out_tensor.?.* = handle;
    return .AION_OK;
}

// ============================================================================
// Model authoring (Builder → compile/export)
//
// Mirrors the Zig `api.Builder` + `Context.compile`/`exportModel`. Values are
// plain `AionValueId` (u32) scoped to a builder — not heap handles. All ~32 ops
// go through ONE entry point, `aion_builder_op`, taking an `AionOpSpec` whose
// attribute union mirrors the core `graph.zig` `Op` union field-for-field.
// ============================================================================

/// Opaque id of a value produced/consumed inside a builder. Mirrors
/// `api.TensorRef` (which is just a `u32`).
pub const AionValueId = u32;

pub const AionUnaryOp = enum(c_int) {
    AION_UNARY_RELU = 0,
    AION_UNARY_GELU = 1,
    AION_UNARY_SILU = 2,
    AION_UNARY_SIGMOID = 3,
    AION_UNARY_TANH = 4,
    AION_UNARY_SQRT = 5,
    AION_UNARY_LOG = 6,
    AION_UNARY_EXP = 7,
    AION_UNARY_ABS = 8,
    AION_UNARY_SIN = 9,
    AION_UNARY_COS = 10,
    AION_UNARY_ROUND = 11,
    AION_UNARY_FLOOR = 12,
};

pub const AionPoolKind = enum(c_int) {
    AION_POOL_MAX = 0,
    AION_POOL_AVG = 1,
    AION_POOL_AVG_UNPADDED = 2,
};

pub const AionBinaryOp = enum(c_int) {
    AION_BINARY_ADD = 0,
    AION_BINARY_SUB = 1,
    AION_BINARY_MUL = 2,
    AION_BINARY_DIV = 3,
    AION_BINARY_EQ = 4,
    AION_BINARY_NE = 5,
    AION_BINARY_LT = 6,
    AION_BINARY_GT = 7,
    AION_BINARY_LE = 8,
    AION_BINARY_GE = 9,
    // 10 was AION_BINARY_GATE, retired: a gated activation is the unary and the
    // multiply the author writes; fusing them is a compile-time schedule that never
    // reaches a graph or an `.aion` (see `graph/opt/fuse_steps.zig`).
    AION_BINARY_MAX = 11,
    AION_BINARY_MIN = 12,
};

pub const AionReduceOp = enum(c_int) {
    AION_REDUCE_SUM = 0,
    AION_REDUCE_MEAN = 1,
    AION_REDUCE_MAX = 2,
    AION_REDUCE_MIN = 3,
};

pub const AionPadMode = enum(c_int) {
    AION_PAD_ZERO = 0,
    AION_PAD_REFLECT = 1,
};

pub const AionInputRoleKind = enum(c_int) {
    AION_ROLE_SEQUENCE_CACHE = 1,
    AION_ROLE_CACHE_WRITE_INDEX = 2,
    AION_ROLE_CACHE_VISIBLE_END = 3,
    AION_ROLE_POSITIONS = 4,
    AION_ROLE_TOKENS = 5,
    AION_ROLE_STATE = 6,
};

/// Op selector for `aion_builder_op`. Each value pairs with the like-named
/// member of `AionOpAttr` (ops with no attributes ignore `attr`).
pub const AionOp = enum(c_int) {
    AION_OP_MATMUL = 0,
    AION_OP_ELEMWISE = 1,
    AION_OP_UNARY = 2,
    AION_OP_SOFTMAX = 3,
    AION_OP_LAYERNORM = 4,
    AION_OP_RMSNORM = 5,
    AION_OP_ATTENTION = 6,
    AION_OP_CONV1D = 7,
    AION_OP_CONV2D = 8,
    AION_OP_COPY = 9,
    AION_OP_ROPE1D = 10,
    AION_OP_SEQUENCE_APPEND = 11,
    AION_OP_REDUCE = 12,
    AION_OP_CONCAT = 13,
    AION_OP_RESHAPE = 14,
    AION_OP_SQUEEZE = 15,
    AION_OP_UNSQUEEZE = 16,
    AION_OP_PERMUTE = 17,
    AION_OP_SLICE = 18,
    AION_OP_PAD = 19,
    AION_OP_RFFT = 20,
    AION_OP_STFT = 21,
    AION_OP_CAST = 22,
    AION_OP_ARGMAX = 23,
    AION_OP_SCATTER = 24,
    AION_OP_GATHER = 25,
    AION_OP_DIM = 26,
    AION_OP_IOTA = 27,
    AION_OP_POOL2D = 28,
    AION_OP_WHERE = 29,
    // Whatever a caller passes, read as an op rather than trusted to be one.
    _,
};

/// Keys a query may attend to; `AION_ATTENTION_UNBOUNDED` on a side means no limit.
/// `chunk > 0` anchors the interval at the query's chunk start.
pub const AionAttentionWindow = extern struct {
    left: u32 = unbounded,
    right: u32 = unbounded,
    chunk: u32 = 0,

    pub const unbounded: u32 = std.math.maxInt(u32);
};

fn cWindow(w: AionAttentionWindow) graph_mod.AttentionWindow {
    return .{ .left = w.left, .right = w.right, .chunk = w.chunk };
}

/// Per-op attributes. Only the member matching `AionOpSpec.op` is read.
pub const AionOpAttr = extern union {
    matmul: extern struct { alpha: f32 },
    elemwise: extern struct { op: AionBinaryOp },
    unary: extern struct { op: AionUnaryOp },
    softmax: extern struct { axis: i32 },
    norm: extern struct { eps: f32, normalized_shape: [*c]const usize, normalized_shape_len: usize },
    attention: extern struct {
        scale: f32,
        window: AionAttentionWindow,
        attn_logits_soft_cap: f32,
        has_query_positions: u8,
        has_kv_lengths: u8,
        has_rel: u8 = 0,
        has_bias: u8 = 0,
        rel_zero_index: usize = 0,
    },
    conv1d: extern struct {
        stride: usize,
        dilation: usize,
        pad_left: usize,
        pad_right: usize,
        groups: usize,
        pad_mode: AionPadMode,
    },
    pool2d: extern struct { kind: AionPoolKind, kernel_h: usize, kernel_w: usize, stride_h: usize, stride_w: usize, dilation_h: usize, dilation_w: usize, pad_top: usize, pad_bottom: usize, pad_left: usize, pad_right: usize, ceil_mode: u32 },
    conv2d: extern struct {
        stride_h: usize,
        stride_w: usize,
        dilation_h: usize,
        dilation_w: usize,
        pad_top: usize,
        pad_bottom: usize,
        pad_left: usize,
        pad_right: usize,
        groups: usize,
        pad_mode: AionPadMode,
    },
    rope1d: extern struct { base_frequency: f32, scale_factor: f32, rope_proportion: f32 },
    reduce: extern struct { op: AionReduceOp, axis: i32, has_axis: u8 },
    concat: extern struct { axis: i32 },
    reshape: extern struct { shape: [*c]const AionDim, shape_len: usize },
    squeeze: extern struct { axis: i32, has_axis: u8 },
    unsqueeze: extern struct { axis: i32 },
    slice: extern struct { starts: [*c]const AionDim, lens: [*c]const AionDim, len: usize },
    stft: extern struct { n_fft: usize, hop_length: usize, center: u8 },
    cast: extern struct { to_dtype: AionDType },
    argmax: extern struct { axis: i32 },
    gather: extern struct { axis: i32, batch_dims: usize },
    permute: extern struct { perm: [*c]const usize, len: usize },
    pad: extern struct { before: [*c]const usize, after: [*c]const usize, len: usize, mode: AionPadMode },
};

/// A single op to append to a builder: which op, its input value ids (like a
/// graph `Node`'s inputs), and its attributes.
pub const AionOpSpec = extern struct {
    op: AionOp,
    inputs: [*c]const AionValueId,
    inputs_len: usize,
    attr: AionOpAttr,
};

pub const AionBuilder = struct {
    owner: *AionContext,
    builder: api.Builder,

    outputs: std.ArrayList(api.NamedTensorRef) = .empty,
    aliases: std.ArrayList(api.OutputAlias) = .empty,
    roles: std.ArrayList(api.InputRoleDecl) = .empty,
    metadata: std.ArrayList(api.ExportMetadata) = .empty,

    /// Stable storage for strings duped out of caller-owned C strings that must
    /// outlive the accumulate call (metadata, dim-symbol names, role symbols).
    str_arena: std.heap.ArenaAllocator,

    fn alloc(self: *AionBuilder) std.mem.Allocator {
        return self.owner.allocator;
    }

    fn dupeStr(self: *AionBuilder, s: []const u8) ![]const u8 {
        const buf = try self.str_arena.allocator().alloc(u8, s.len);
        @memcpy(buf, s);
        return buf;
    }
};

fn unaryFromC(op: AionUnaryOp) types.UnaryOp {
    return switch (op) {
        .AION_UNARY_RELU => .relu,
        .AION_UNARY_GELU => .gelu,
        .AION_UNARY_SILU => .silu,
        .AION_UNARY_SIGMOID => .sigmoid,
        .AION_UNARY_TANH => .tanh,
        .AION_UNARY_SQRT => .sqrt,
        .AION_UNARY_LOG => .log,
        .AION_UNARY_EXP => .exp,
        .AION_UNARY_ABS => .abs,
        .AION_UNARY_SIN => .sin,
        .AION_UNARY_COS => .cos,
        .AION_UNARY_ROUND => .round,
        .AION_UNARY_FLOOR => .floor,
    };
}

fn poolKindFromC(kind: AionPoolKind) window.PoolKind {
    return switch (kind) {
        .AION_POOL_MAX => .max,
        .AION_POOL_AVG => .avg,
        .AION_POOL_AVG_UNPADDED => .avg_unpadded,
    };
}

fn binaryFromC(op: AionBinaryOp) types.ElemwiseBinaryOp {
    return switch (op) {
        .AION_BINARY_ADD => .add,
        .AION_BINARY_SUB => .sub,
        .AION_BINARY_MUL => .mul,
        .AION_BINARY_DIV => .div,
        .AION_BINARY_EQ => .eq,
        .AION_BINARY_NE => .ne,
        .AION_BINARY_LT => .lt,
        .AION_BINARY_GT => .gt,
        .AION_BINARY_LE => .le,
        .AION_BINARY_GE => .ge,
        .AION_BINARY_MAX => .max,
        .AION_BINARY_MIN => .min,
    };
}

fn reduceFromC(op: AionReduceOp) types.ReduceOp {
    return switch (op) {
        .AION_REDUCE_SUM => .sum,
        .AION_REDUCE_MEAN => .mean,
        .AION_REDUCE_MAX => .max,
        .AION_REDUCE_MIN => .min,
    };
}

fn padModeFromC(m: AionPadMode) types.PadMode {
    return switch (m) {
        .AION_PAD_ZERO => .zero,
        .AION_PAD_REFLECT => .reflect,
    };
}

fn roleKindFromC(k: AionInputRoleKind) pkg_types.InputRoleKind {
    return switch (k) {
        .AION_ROLE_SEQUENCE_CACHE => .sequence_cache,
        .AION_ROLE_CACHE_WRITE_INDEX => .cache_write_index,
        .AION_ROLE_CACHE_VISIBLE_END => .cache_visible_end,
        .AION_ROLE_POSITIONS => .positions,
        .AION_ROLE_TOKENS => .tokens,
        .AION_ROLE_STATE => .state,
    };
}

fn vref(id: AionValueId) api.TensorRef {
    return .{ .value = id };
}

pub export fn aion_builder_create(ctx_opt: ?*AionContext, out_builder: ?*?*AionBuilder) callconv(.c) AionStatus {
    beginCall("builder_create");
    return endCall(builderCreate(ctx_opt, out_builder));
}

fn builderCreate(ctx_opt: ?*AionContext, out_builder: ?*?*AionBuilder) AionStatus {
    const ctx: *AionContext = ctx_opt orelse return .AION_INVALID_ARGUMENT;
    ctx.enter();
    defer ctx.leave();
    if (out_builder == null) return .AION_INVALID_ARGUMENT;
    out_builder.?.* = null;

    const b: *AionBuilder = library_allocator.create(AionBuilder) catch {
        setLastError(error.OutOfMemory);
        return .AION_OUT_OF_MEMORY;
    };
    b.* = .{
        .owner = ctx,
        .builder = api.Builder.init(&ctx.ctx),
        .str_arena = std.heap.ArenaAllocator.init(ctx.allocator),
    };
    out_builder.?.* = b;
    return .AION_OK;
}

pub export fn aion_builder_destroy(b_opt: ?*AionBuilder) callconv(.c) void {
    const b: *AionBuilder = b_opt orelse return;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    const a = b.owner.allocator;
    b.outputs.deinit(a);
    b.aliases.deinit(a);
    b.roles.deinit(a);
    b.metadata.deinit(a);
    b.str_arena.deinit();
    b.builder.deinit();
    library_allocator.destroy(b);
}

pub export fn aion_builder_input(
    b_opt: ?*AionBuilder,
    dtype_c: AionDType,
    rank: usize,
    shape_ptr: [*c]const usize,
    out_value: ?*AionValueId,
) callconv(.c) AionStatus {
    beginCall("builder_input");
    return endCall(builderInput(b_opt, dtype_c, rank, shape_ptr, out_value));
}

fn builderInput(
    b_opt: ?*AionBuilder,
    dtype_c: AionDType,
    rank: usize,
    shape_ptr: [*c]const usize,
    out_value: ?*AionValueId,
) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    if (out_value == null) return .AION_INVALID_ARGUMENT;
    const shape: []const usize = getShapeSlice(rank, shape_ptr) orelse return .AION_INVALID_ARGUMENT;
    const dt: types.DType = dtypeFromC(dtype_c) orelse return .AION_INVALID_ARGUMENT;
    const ref = b.builder.input(dt, shape) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    out_value.?.* = ref.value;
    return .AION_OK;
}

pub export fn aion_builder_name(b_opt: ?*AionBuilder, value: AionValueId, name: ?[*:0]const u8) callconv(.c) AionStatus {
    beginCall("builder_name");
    return endCall(builderName(b_opt, value, name));
}

fn builderName(b_opt: ?*AionBuilder, value: AionValueId, name: ?[*:0]const u8) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    if (name == null) return .AION_INVALID_ARGUMENT;
    _ = b.builder.name(vref(value), std.mem.span(name.?)) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    return .AION_OK;
}

/// The dtype a view binds as when the caller names none: its own, where the core
/// has it; bf16 and float64 as f32, int64 as i32.
fn viewDType(elem: api.HostElem) types.DType {
    return switch (elem) {
        .f64, .f32, .bf16 => .f32,
        .f16 => .f16,
        .i64, .i32 => .i32,
        .i8 => .i8,
    };
}

/// A borrowed weight's DLPack owner, handed back once the core is done with the
/// memory. Disarmed when binding fails, since the caller then keeps it.
const LentWeight = struct {
    managed: *DLManagedTensorVersioned,
    armed: bool = true,

    fn release(ctx: ?*anyopaque) callconv(.c) void {
        const self: *LentWeight = @ptrCast(@alignCast(ctx.?));
        if (self.armed) releaseManaged(self.managed);
        library_allocator.destroy(self);
    }
};

/// Bind host memory as a weight (see aion.h): borrowed when it already is the
/// weight's dtype and layout, else converted once; a quantized one is read when an
/// op fixes the axis its blocks run along.
pub export fn aion_builder_param(
    b_opt: ?*AionBuilder,
    view_opt: ?*DLManagedTensorVersioned,
    dtype_c: ?*const AionDType,
    name: ?[*:0]const u8,
    out_value: ?*AionValueId,
) callconv(.c) AionStatus {
    beginCall("builder_param");
    return endCall(builderParam(b_opt, view_opt, dtype_c, name, out_value));
}

fn builderParam(
    b_opt: ?*AionBuilder,
    view_opt: ?*DLManagedTensorVersioned,
    dtype_c: ?*const AionDType,
    name: ?[*:0]const u8,
    out_value: ?*AionValueId,
) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    const managed = view_opt orelse return .AION_INVALID_ARGUMENT;
    const out = out_value orelse return .AION_INVALID_ARGUMENT;
    if (managed.version.major != dlpack_major) return fail(.AION_UNSUPPORTED, "DLPack major version {d}; aion reads {d}", .{ managed.version.major, dlpack_major });
    const param_name: ?[]const u8 = if (name) |n| std.mem.span(n) else null;
    if (param_name) |n| if (n.len == 0) return fail(.AION_INVALID_ARGUMENT, "an empty name; pass NULL for a positional one", .{});

    var buf: ViewBuf = .{};
    var view = viewFromDL(api.HostView, &managed.dl_tensor, buf.dims()) orelse return .AION_INVALID_ARGUMENT;
    const dtype: types.DType = if (dtype_c) |d| dtypeFromC(d.*) orelse return .AION_INVALID_ARGUMENT else viewDType(view.elem);

    // Each call is a new weight: memory has no identity aion can trust once its
    // owner may free it, so binding one twice is the caller's to avoid.
    if (dtype.info().is_quantized) {
        if (!view.elem.convertsTo(.f32)) return fail(.AION_INVALID_ARGUMENT, "{s} quantizes float memory, not {s}", .{ @tagName(dtype), @tagName(view.elem) });
        // Read once an op fixes the blocking axis, so its dims live with the
        // builder, and its owner hears back only then (or when the builder goes).
        const arena = b.str_arena.allocator();
        const dims: ViewDims = .{
            .shape = arena.alloc(usize, api.host_view_max_rank) catch return .AION_OUT_OF_MEMORY,
            .strides = arena.alloc(isize, api.host_view_max_rank) catch return .AION_OUT_OF_MEMORY,
        };
        const held = viewFromDL(api.HostView, &managed.dl_tensor, dims).?;
        const ref = b.builder.paramView(dtype, held, param_name, .{ .ctx = managed, .func = releaseManaged }) catch |e| {
            setLastError(e);
            return mapError(e);
        };
        out.* = ref.value;
        return .AION_OK;
    }

    // The runtime represents a scalar as shape [1]: the same one element.
    if (view.shape.len == 0) {
        buf.shape[0] = 1;
        view.shape = buf.shape[0..1];
        view.strides = null;
    }
    const elem = api.HostElem.of(dtype).?;
    // Borrowed only when the bytes already are the weight's: its dtype, row-major,
    // aligned to its element. Anything else takes the one converting copy.
    const borrowable = view.elem == elem and view.isContiguous() and std.mem.isAligned(@intFromPtr(view.data), elem.bytes());
    var lent: ?*LentWeight = null;
    const t: api.Tensor = if (borrowable) blk: {
        const l = library_allocator.create(LentWeight) catch return .AION_OUT_OF_MEMORY;
        l.* = .{ .managed = managed };
        lent = l;
        break :blk owner.ctx.borrow(dtype, view.shape, view.data[0 .. view.count() * elem.bytes()], l, LentWeight.release) catch |e| {
            library_allocator.destroy(l);
            setLastError(e);
            return mapError(e);
        };
    } else owner.ctx.fromView(dtype, view) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    // The builder holds the weight from here; this handle's hold goes either way.
    const bound = if (param_name) |n| b.builder.paramNamed(t, n, .{}) else b.builder.param(t);
    const ref = bound catch |e| {
        if (lent) |l| l.armed = false; // a failed call leaves `view` with the caller
        t.release();
        setLastError(e);
        return mapError(e);
    };
    t.release();
    // Converted: the copy is the weight, so the caller's memory is done with.
    if (lent == null) releaseManaged(managed);
    out.* = ref.value;
    return .AION_OK;
}

// --- scopes ------------------------------------------------------------------
// Scopes nest, so a module tree produces `state_dict`-style parameter paths.
// `begin_*` hands back the depth it opened at; pass that to `end_scope`, which
// closes every scope at or below it (so an early return cannot leak a level).

pub export fn aion_builder_begin_scope(
    b_opt: ?*AionBuilder,
    name: ?[*:0]const u8,
    out_depth: ?*usize,
) callconv(.c) AionStatus {
    beginCall("builder_begin_scope");
    return endCall(builderBeginScope(b_opt, name, out_depth));
}

fn builderBeginScope(
    b_opt: ?*AionBuilder,
    name: ?[*:0]const u8,
    out_depth: ?*usize,
) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    if (name == null) return .AION_INVALID_ARGUMENT;

    const scope = b.builder.beginScope(std.mem.span(name.?)) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    if (out_depth) |o| o.* = scope.depth;
    return .AION_OK;
}

pub export fn aion_builder_end_scope(b_opt: ?*AionBuilder, depth: usize) callconv(.c) AionStatus {
    beginCall("builder_end_scope");
    return endCall(builderEndScope(b_opt, depth));
}

fn builderEndScope(b_opt: ?*AionBuilder, depth: usize) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    b.builder.endScopeAtDepth(depth);
    return .AION_OK;
}

pub export fn aion_builder_scope_path(
    b_opt: ?*const AionBuilder,
    buf: [*c]u8,
    cap: usize,
    out_len: ?*usize,
) callconv(.c) AionStatus {
    beginCall("builder_scope_path");
    return endCall(builderScopePath(b_opt, buf, cap, out_len));
}

fn builderScopePath(
    b_opt: ?*const AionBuilder,
    buf: [*c]u8,
    cap: usize,
    out_len: ?*usize,
) AionStatus {
    const b: *const AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    copyStringToBuf(b.builder.scopePath(), buf, cap, out_len);
    return .AION_OK;
}

// --- synthesized constants ----------------------------------------------------
// Several ops require an operand where the maths wants a number. These bind (and
// cache) that operand, so a model that needs the same identity vector or scalar in
// many layers pays for one.

/// A cached one-element f32 constant, for scalar affine through the broadcast op.
pub export fn aion_builder_constant(
    b_opt: ?*AionBuilder,
    value: f32,
    out_value: ?*AionValueId,
) callconv(.c) AionStatus {
    beginCall("builder_constant");
    return endCall(builderConstant(b_opt, value, out_value));
}

fn builderConstant(
    b_opt: ?*AionBuilder,
    value: f32,
    out_value: ?*AionValueId,
) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    if (out_value == null) return .AION_INVALID_ARGUMENT;

    const ref = b.builder.constant(value) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    out_value.?.* = ref.value;
    return .AION_OK;
}

/// A cached `[dim]` f32 vector filled with `fill` — the identity `gamma` (1.0) or
/// `beta` (0.0) of a norm.
pub export fn aion_builder_filled_vec(
    b_opt: ?*AionBuilder,
    dim: usize,
    fill: f32,
    out_value: ?*AionValueId,
) callconv(.c) AionStatus {
    beginCall("builder_filled_vec");
    return endCall(builderFilledVec(b_opt, dim, fill, out_value));
}

fn builderFilledVec(
    b_opt: ?*AionBuilder,
    dim: usize,
    fill: f32,
    out_value: ?*AionValueId,
) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    if (out_value == null) return .AION_INVALID_ARGUMENT;

    const ref = (if (fill == 0.0) b.builder.zeros(dim) else if (fill == 1.0) b.builder.ones(dim) else {
        setLastError(error.InvalidArgument);
        return .AION_INVALID_ARGUMENT;
    }) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    out_value.?.* = ref.value;
    return .AION_OK;
}

/// 0 = not a bound parameter, 1 = a user-supplied weight, 2 = a synthesized
/// constant. Distinguishes model state from operands the Builder had to invent.
pub export fn aion_builder_param_kind(
    b_opt: ?*const AionBuilder,
    value: AionValueId,
    out_kind: ?*u32,
) callconv(.c) AionStatus {
    beginCall("builder_param_kind");
    return endCall(builderParamKind(b_opt, value, out_kind));
}

fn builderParamKind(
    b_opt: ?*const AionBuilder,
    value: AionValueId,
    out_kind: ?*u32,
) AionStatus {
    const b: *const AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    if (out_kind == null) return .AION_INVALID_ARGUMENT;
    out_kind.?.* = switch (b.builder.paramKind(vref(value)) orelse {
        out_kind.?.* = 0;
        return .AION_OK;
    }) {
        .user => 1,
        .synthesized => 2,
    };
    return .AION_OK;
}

/// The debug name attached to a value, or empty when it has none.
///
/// This is the name that lands in the package and that load/swap-by-name uses, so
/// reading it back is how a caller sees a model's parameter paths without
/// recomputing them.
pub export fn aion_builder_value_name(
    b_opt: ?*const AionBuilder,
    value: AionValueId,
    buf: [*c]u8,
    cap: usize,
    out_len: ?*usize,
) callconv(.c) AionStatus {
    beginCall("builder_value_name");
    return endCall(builderValueName(b_opt, value, buf, cap, out_len));
}

fn builderValueName(
    b_opt: ?*const AionBuilder,
    value: AionValueId,
    buf: [*c]u8,
    cap: usize,
    out_len: ?*usize,
) AionStatus {
    const b: *const AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    copyStringToBuf(b.builder.valueName(vref(value)) orelse "", buf, cap, out_len);
    return .AION_OK;
}

/// Whether the graph binds a parameter under `name`, of either kind.
pub export fn aion_builder_has_param_named(
    b_opt: ?*const AionBuilder,
    name: ?[*:0]const u8,
    out_found: ?*u8,
) callconv(.c) AionStatus {
    beginCall("builder_has_param_named");
    return endCall(builderHasParamNamed(b_opt, name, out_found));
}

fn builderHasParamNamed(
    b_opt: ?*const AionBuilder,
    name: ?[*:0]const u8,
    out_found: ?*u8,
) AionStatus {
    const b: *const AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    if (name == null or out_found == null) return .AION_INVALID_ARGUMENT;
    out_found.?.* = if (b.builder.hasParamNamed(std.mem.span(name.?))) 1 else 0;
    return .AION_OK;
}

/// Authoring-time shape introspection (available thanks to eager per-op
/// inference). Shapes reflect the authoring *placeholder* sizes: an axis declared
/// dynamic reports the size it was declared with, propagated through derived
/// values. Mirrors the tensor rank/shape/dtype readers.
pub export fn aion_builder_value_rank(b_opt: ?*const AionBuilder, value: AionValueId, out_rank: ?*usize) callconv(.c) AionStatus {
    beginCall("builder_value_rank");
    return endCall(builderValueRank(b_opt, value, out_rank));
}

fn builderValueRank(b_opt: ?*const AionBuilder, value: AionValueId, out_rank: ?*usize) AionStatus {
    const b: *const AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    if (out_rank == null) return .AION_INVALID_ARGUMENT;
    const shape = b.builder.knownShape(vref(value)) orelse return .AION_INVALID_ARGUMENT;
    out_rank.?.* = shape.len;
    return .AION_OK;
}

pub export fn aion_builder_value_shape(b_opt: ?*const AionBuilder, value: AionValueId, out_dims: [*c]usize, out_rank: usize) callconv(.c) AionStatus {
    beginCall("builder_value_shape");
    return endCall(builderValueShape(b_opt, value, out_dims, out_rank));
}

fn builderValueShape(b_opt: ?*const AionBuilder, value: AionValueId, out_dims: [*c]usize, out_rank: usize) AionStatus {
    const b: *const AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    if (out_dims == null) return .AION_INVALID_ARGUMENT;
    const shape = b.builder.knownShape(vref(value)) orelse return .AION_INVALID_ARGUMENT;
    if (out_rank != shape.len) return fail(.AION_INVALID_ARGUMENT, "out_rank {d}, but the rank is {d}", .{ out_rank, shape.len });
    @memcpy(out_dims[0..out_rank], shape);
    return .AION_OK;
}

/// One axis's length. `formula` is 0 for a fixed one, else one more than the index of
/// the builder's formula for it, so a zeroed struct with a size is a fixed length.
pub const AionDim = extern struct {
    size: usize,
    formula: u32,

    fn of(d: Dim) AionDim {
        return .{ .size = d.size, .formula = if (d.formula) |f| f + 1 else 0 };
    }

    fn dim(self: AionDim) Dim {
        return .{ .size = self.size, .formula = if (self.formula == 0) null else self.formula - 1 };
    }
};

const Dim = api.Dim;

fn dimsFromC(buf: *[8]Dim, in_dims: [*c]const AionDim, len: usize) api.Builder.Error![]const Dim {
    if (in_dims == null or len > buf.len) return api.Builder.Error.InvalidArgument;
    for (in_dims[0..len], buf[0..len]) |d, *out| out.* = d.dim();
    return buf[0..len];
}

pub const AionDimOp = enum(c_int) {
    AION_DIM_ADD = 0,
    AION_DIM_SUB = 1,
    AION_DIM_MUL = 2,
    AION_DIM_FLOOR_DIV = 3,
    AION_DIM_MAX = 4,
};

/// The lengths of `value`'s axes: a binding rebuilds a shape out of these, and an axis
/// that is free stays so.
pub export fn aion_builder_value_dims(b_opt: ?*const AionBuilder, value: AionValueId, out_dims: [*c]AionDim, out_rank: usize) callconv(.c) AionStatus {
    beginCall("builder_value_dims");
    return endCall(builderValueDims(b_opt, value, out_dims, out_rank));
}

fn builderValueDims(b_opt: ?*const AionBuilder, value: AionValueId, out_dims: [*c]AionDim, out_rank: usize) AionStatus {
    const b: *const AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    if (out_dims == null) return .AION_INVALID_ARGUMENT;
    const dims = b.builder.dims(vref(value)) catch return .AION_INVALID_ARGUMENT;
    if (out_rank != dims.rank) return fail(.AION_INVALID_ARGUMENT, "out_rank {d}, but the rank is {d}", .{ out_rank, dims.rank });
    for (dims.slice(), out_dims[0..out_rank]) |d, *out| out.* = .of(d);
    return .AION_OK;
}

/// The free length some input declared as `name`.
pub export fn aion_builder_dim_named(b_opt: ?*const AionBuilder, name: ?[*:0]const u8, out_dim: ?*AionDim) callconv(.c) AionStatus {
    beginCall("builder_dim_named");
    return endCall(builderDimNamed(b_opt, name, out_dim));
}

fn builderDimNamed(b_opt: ?*const AionBuilder, name: ?[*:0]const u8, out_dim: ?*AionDim) AionStatus {
    const b: *const AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    const out = out_dim orelse return .AION_INVALID_ARGUMENT;
    const text = std.mem.span(name orelse return .AION_INVALID_ARGUMENT);
    out.* = .of(b.builder.dimNamed(text) orelse return fail(.AION_INVALID_ARGUMENT, "no input declares a dynamic axis \"{s}\"", .{text}));
    return .AION_OK;
}

pub export fn aion_builder_dim_op(b_opt: ?*AionBuilder, op: AionDimOp, lhs: AionDim, rhs: AionDim, out_dim: ?*AionDim) callconv(.c) AionStatus {
    beginCall("builder_dim_op");
    return endCall(builderDimOp(b_opt, op, lhs, rhs, out_dim));
}

fn builderDimOp(b_opt: ?*AionBuilder, op: AionDimOp, lhs: AionDim, rhs: AionDim, out_dim: ?*AionDim) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    const out = out_dim orelse return .AION_INVALID_ARGUMENT;
    out.* = .of(b.builder.dimOp(switch (op) {
        .AION_DIM_ADD => .add,
        .AION_DIM_SUB => .sub,
        .AION_DIM_MUL => .mul,
        .AION_DIM_FLOOR_DIV => .floor_div,
        .AION_DIM_MAX => .max,
    }, lhs.dim(), rhs.dim()) catch |e| {
        setLastError(e);
        return mapError(e);
    });
    return .AION_OK;
}

/// `dim` the way it would be typed, `(T + 1) // 2`, read like the other strings.
pub export fn aion_builder_dim_text(b_opt: ?*const AionBuilder, dim: AionDim, buf: [*c]u8, cap: usize, out_len: ?*usize) callconv(.c) AionStatus {
    beginCall("builder_dim_text");
    return endCall(builderDimText(b_opt, dim, buf, cap, out_len));
}

fn builderDimText(b_opt: ?*const AionBuilder, dim: AionDim, buf: [*c]u8, cap: usize, out_len: ?*usize) AionStatus {
    const b: *const AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    return dimText(&b.builder, dim, buf, cap, out_len);
}

/// `dim` as text, from the builder or the model whose formulas it is over.
fn dimText(source: anytype, dim: AionDim, buf: [*c]u8, cap: usize, out_len: ?*usize) AionStatus {
    var text: std.Io.Writer.Allocating = .init(library_allocator);
    defer text.deinit();
    source.writeDim(dim.dim(), &text.writer) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    copyStringToBuf(text.written(), buf, cap, out_len);
    return .AION_OK;
}

pub export fn aion_builder_value_dtype(b_opt: ?*const AionBuilder, value: AionValueId, out_dtype: ?*AionDType) callconv(.c) AionStatus {
    beginCall("builder_value_dtype");
    return endCall(builderValueDtype(b_opt, value, out_dtype));
}

fn builderValueDtype(b_opt: ?*const AionBuilder, value: AionValueId, out_dtype: ?*AionDType) AionStatus {
    const b: *const AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    if (out_dtype == null) return .AION_INVALID_ARGUMENT;
    const dt = b.builder.dtypeOf(vref(value)) orelse return .AION_INVALID_ARGUMENT;
    out_dtype.?.* = dtypeToC(dt);
    return .AION_OK;
}

fn builderOpImpl(b: *AionBuilder, spec: *const AionOpSpec) api.Builder.Error!AionValueId {
    const bld = &b.builder;
    const n = spec.inputs_len;
    // Bounds helper: require at least `k` inputs.
    const need = struct {
        fn f(cnt: usize, k: usize, ptr: [*c]const AionValueId) api.Builder.Error!void {
            if (cnt < k or (k > 0 and ptr == null)) return api.Builder.Error.InvalidArgument;
        }
    }.f;
    const in = struct {
        fn f(s: *const AionOpSpec, i: usize) api.TensorRef {
            return .{ .value = s.inputs[i] };
        }
    }.f;

    const out: api.TensorRef = switch (spec.op) {
        .AION_OP_MATMUL => blk: {
            try need(n, 2, spec.inputs);
            break :blk try bld.matmul(in(spec, 0), in(spec, 1), spec.attr.matmul.alpha);
        },
        .AION_OP_ELEMWISE => blk: {
            try need(n, 2, spec.inputs);
            break :blk try bld.elemwiseBinary(binaryFromC(spec.attr.elemwise.op), in(spec, 0), in(spec, 1));
        },
        .AION_OP_UNARY => blk: {
            try need(n, 1, spec.inputs);
            break :blk try bld.unary(unaryFromC(spec.attr.unary.op), in(spec, 0));
        },
        .AION_OP_WHERE => blk: {
            try need(n, 3, spec.inputs);
            break :blk try bld.where(in(spec, 0), in(spec, 1), in(spec, 2));
        },
        .AION_OP_SOFTMAX => blk: {
            try need(n, 1, spec.inputs);
            break :blk try bld.softmax(in(spec, 0), spec.attr.softmax.axis);
        },
        .AION_OP_LAYERNORM, .AION_OP_RMSNORM => blk: {
            try need(n, 3, spec.inputs);
            if (spec.attr.norm.normalized_shape == null) return api.Builder.Error.InvalidArgument;
            const ns = spec.attr.norm.normalized_shape[0..spec.attr.norm.normalized_shape_len];
            break :blk if (spec.op == .AION_OP_LAYERNORM)
                try bld.layernorm(in(spec, 0), in(spec, 1), in(spec, 2), spec.attr.norm.eps, ns)
            else
                try bld.rmsnorm(in(spec, 0), in(spec, 1), in(spec, 2), spec.attr.norm.eps, ns);
        },
        .AION_OP_ATTENTION => blk: {
            try need(n, 3, spec.inputs);
            const a = spec.attr.attention;
            var next: usize = 3;
            var opt: [4]?api.TensorRef = @splat(null);
            for ([_]u8{ a.has_query_positions, a.has_kv_lengths, a.has_rel, a.has_bias }, &opt) |flag, *slot| if (flag != 0) {
                if (next >= n) return api.Builder.Error.InvalidArgument;
                slot.* = in(spec, next);
                next += 1;
            };
            if (next != n) return api.Builder.Error.InvalidArgument;
            break :blk try bld.attention(in(spec, 0), in(spec, 1), in(spec, 2), .{
                .query_positions = opt[0],
                .kv_lengths = opt[1],
                .rel = opt[2],
                .rel_zero_index = a.rel_zero_index,
                .bias = opt[3],
            }, a.scale, cWindow(a.window), a.attn_logits_soft_cap);
        },
        .AION_OP_CONV1D => blk: {
            try need(n, 2, spec.inputs);
            const bias: ?api.TensorRef = if (n >= 3) in(spec, 2) else null;
            break :blk try bld.conv1dPadMode(
                in(spec, 0),
                in(spec, 1),
                bias,
                spec.attr.conv1d.stride,
                spec.attr.conv1d.dilation,
                spec.attr.conv1d.pad_left,
                spec.attr.conv1d.pad_right,
                padModeFromC(spec.attr.conv1d.pad_mode),
                spec.attr.conv1d.groups,
            );
        },
        .AION_OP_POOL2D => blk: {
            try need(n, 1, spec.inputs);
            const p = spec.attr.pool2d;
            if (p.ceil_mode > 1) return error.InvalidArgument;
            break :blk try bld.pool2D(in(spec, 0), .{ .kind = poolKindFromC(p.kind), .kernel_h = p.kernel_h, .kernel_w = p.kernel_w, .stride_h = p.stride_h, .stride_w = p.stride_w, .dilation_h = p.dilation_h, .dilation_w = p.dilation_w, .pad_top = p.pad_top, .pad_bottom = p.pad_bottom, .pad_left = p.pad_left, .pad_right = p.pad_right, .ceil_mode = p.ceil_mode != 0 });
        },
        .AION_OP_CONV2D => blk: {
            try need(n, 2, spec.inputs);
            const bias: ?api.TensorRef = if (n >= 3) in(spec, 2) else null;
            const c = spec.attr.conv2d;
            break :blk try bld.conv2dPadMode(
                in(spec, 0),
                in(spec, 1),
                bias,
                c.stride_h,
                c.stride_w,
                c.dilation_h,
                c.dilation_w,
                c.pad_top,
                c.pad_bottom,
                c.pad_left,
                c.pad_right,
                padModeFromC(c.pad_mode),
                c.groups,
            );
        },
        .AION_OP_COPY => blk: {
            try need(n, 1, spec.inputs);
            break :blk try bld.copy(in(spec, 0));
        },
        .AION_OP_ROPE1D => blk: {
            try need(n, 2, spec.inputs);
            break :blk try bld.rope1d(in(spec, 0), in(spec, 1), spec.attr.rope1d.base_frequency, spec.attr.rope1d.scale_factor, spec.attr.rope1d.rope_proportion);
        },
        .AION_OP_SEQUENCE_APPEND => blk: {
            try need(n, 3, spec.inputs);
            break :blk try bld.sequenceAppend(in(spec, 0), in(spec, 1), in(spec, 2));
        },
        .AION_OP_REDUCE => blk: {
            try need(n, 1, spec.inputs);
            break :blk if (spec.attr.reduce.has_axis != 0)
                try bld.reduceAxis(reduceFromC(spec.attr.reduce.op), in(spec, 0), spec.attr.reduce.axis)
            else
                try bld.reduce(reduceFromC(spec.attr.reduce.op), in(spec, 0));
        },
        .AION_OP_CONCAT => blk: {
            try need(n, 1, spec.inputs);
            if (n > 16) return api.Builder.Error.InvalidArgument;
            var refs: [16]api.TensorRef = undefined;
            var i: usize = 0;
            while (i < n) : (i += 1) refs[i] = in(spec, i);
            break :blk try bld.concat(refs[0..n], spec.attr.concat.axis);
        },
        .AION_OP_RESHAPE => blk: {
            try need(n, 1, spec.inputs);
            var buf: [8]Dim = undefined;
            break :blk try bld.reshapeDims(in(spec, 0), try dimsFromC(&buf, spec.attr.reshape.shape, spec.attr.reshape.shape_len));
        },
        .AION_OP_SQUEEZE => blk: {
            try need(n, 1, spec.inputs);
            const axis: ?i32 = if (spec.attr.squeeze.has_axis != 0) spec.attr.squeeze.axis else null;
            break :blk try bld.squeeze(in(spec, 0), axis);
        },
        .AION_OP_UNSQUEEZE => blk: {
            try need(n, 1, spec.inputs);
            break :blk try bld.unsqueeze(in(spec, 0), spec.attr.unsqueeze.axis);
        },
        .AION_OP_PERMUTE => blk: {
            try need(n, 1, spec.inputs);
            const a = spec.attr.permute;
            if (a.perm == null or a.len == 0) return api.Builder.Error.InvalidArgument;
            break :blk try bld.permute(in(spec, 0), a.perm[0..a.len]);
        },
        .AION_OP_PAD => blk: {
            try need(n, 1, spec.inputs);
            const a = spec.attr.pad;
            if (a.before == null or a.after == null or a.len == 0) return api.Builder.Error.InvalidArgument;
            break :blk try bld.pad(in(spec, 0), a.before[0..a.len], a.after[0..a.len], padModeFromC(a.mode));
        },
        .AION_OP_SLICE => blk: {
            try need(n, 1, spec.inputs);
            const a = spec.attr.slice;
            var starts: [8]Dim = undefined;
            var lens: [8]Dim = undefined;
            break :blk try bld.sliceDims(in(spec, 0), try dimsFromC(&starts, a.starts, a.len), try dimsFromC(&lens, a.lens, a.len));
        },
        .AION_OP_RFFT => blk: {
            try need(n, 1, spec.inputs);
            break :blk try bld.rfft(in(spec, 0));
        },
        .AION_OP_STFT => blk: {
            try need(n, 2, spec.inputs);
            break :blk try bld.stft(in(spec, 0), in(spec, 1), spec.attr.stft.n_fft, spec.attr.stft.hop_length, spec.attr.stft.center != 0);
        },
        .AION_OP_CAST => blk: {
            try need(n, 1, spec.inputs);
            const to = dtypeFromC(spec.attr.cast.to_dtype) orelse return api.Builder.Error.InvalidArgument;
            break :blk try bld.cast(in(spec, 0), to);
        },
        .AION_OP_ARGMAX => blk: {
            try need(n, 1, spec.inputs);
            break :blk try bld.argmax(in(spec, 0), spec.attr.argmax.axis);
        },
        .AION_OP_SCATTER => blk: {
            try need(n, 3, spec.inputs);
            break :blk try bld.scatter(in(spec, 0), in(spec, 1), in(spec, 2), spec.attr.gather.axis, spec.attr.gather.batch_dims);
        },
        .AION_OP_GATHER => blk: {
            try need(n, 2, spec.inputs);
            break :blk try bld.gather(in(spec, 0), in(spec, 1), spec.attr.gather.axis, spec.attr.gather.batch_dims);
        },
        .AION_OP_DIM => blk: {
            try need(n, 1, spec.inputs);
            break :blk try bld.dimSize(in(spec, 0), spec.attr.argmax.axis);
        },
        .AION_OP_IOTA => blk: {
            try need(n, 1, spec.inputs);
            break :blk try bld.iota(in(spec, 0), spec.attr.argmax.axis);
        },
        _ => return error.InvalidArgument,
    };
    return out.value;
}

pub export fn aion_builder_op(b_opt: ?*AionBuilder, spec_opt: ?*const AionOpSpec, out_value: ?*AionValueId) callconv(.c) AionStatus {
    beginCall("builder_op");
    return endCall(builderOp(b_opt, spec_opt, out_value));
}

fn builderOp(b_opt: ?*AionBuilder, spec_opt: ?*const AionOpSpec, out_value: ?*AionValueId) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    if (out_value == null) return .AION_INVALID_ARGUMENT;
    const spec: *const AionOpSpec = spec_opt orelse return .AION_INVALID_ARGUMENT;
    const vid = builderOpImpl(b, spec) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    out_value.?.* = vid;
    return .AION_OK;
}

/// Region id returned by `aion_builder_end_region`, consumed by if/loop.
pub const AionRegionId = u32;

pub export fn aion_builder_begin_region(b_opt: ?*AionBuilder) callconv(.c) AionStatus {
    beginCall("builder_begin_region");
    return endCall(builderBeginRegion(b_opt));
}

fn builderBeginRegion(b_opt: ?*AionBuilder) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    b.builder.beginRegion() catch |e| {
        setLastError(e);
        return mapError(e);
    };
    return .AION_OK;
}

pub export fn aion_builder_end_region(
    b_opt: ?*AionBuilder,
    outputs_ptr: [*c]const AionValueId,
    outputs_len: usize,
    out_region: ?*AionRegionId,
) callconv(.c) AionStatus {
    beginCall("builder_end_region");
    return endCall(builderEndRegion(b_opt, outputs_ptr, outputs_len, out_region));
}

fn builderEndRegion(
    b_opt: ?*AionBuilder,
    outputs_ptr: [*c]const AionValueId,
    outputs_len: usize,
    out_region: ?*AionRegionId,
) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    if (out_region == null) return .AION_INVALID_ARGUMENT;
    if (outputs_len == 0 or outputs_len > 16 or outputs_ptr == null) return .AION_INVALID_ARGUMENT;

    var refs: [16]api.TensorRef = undefined;
    var i: usize = 0;
    while (i < outputs_len) : (i += 1) refs[i] = vref(outputs_ptr[i]);
    const rid = b.builder.endRegion(refs[0..outputs_len]) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    out_region.?.* = rid;
    return .AION_OK;
}

pub export fn aion_builder_if(
    b_opt: ?*AionBuilder,
    cond: AionValueId,
    then_region: AionRegionId,
    else_region: AionRegionId,
    out_value: ?*AionValueId,
) callconv(.c) AionStatus {
    beginCall("builder_if");
    return endCall(builderIf(b_opt, cond, then_region, else_region, out_value));
}

fn builderIf(
    b_opt: ?*AionBuilder,
    cond: AionValueId,
    then_region: AionRegionId,
    else_region: AionRegionId,
    out_value: ?*AionValueId,
) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    if (out_value == null) return .AION_INVALID_ARGUMENT;
    const ref = b.builder.ifThenElse(vref(cond), then_region, else_region) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    out_value.?.* = ref.value;
    return .AION_OK;
}

/// Loop. `out_values` must hold `carried_len` ids (the final carried values);
/// single-carry loops pass `carried_len == 1`. `has_cond_carry == 0` means no
/// continue-predicate carry.
/// Top-k along `axis`. Writes the values id and the i32 indices id; both are the
/// input's shape with `axis` resized to `k`, sorted best-first with ties going to
/// the lowest index. `largest == 0` selects the k smallest. Multi-output, so it is
/// its own entry rather than an `aion_builder_op` spec.
pub export fn aion_builder_topk(
    b_opt: ?*AionBuilder,
    x: AionValueId,
    k: usize,
    axis: i32,
    largest: u8,
    out_values: [*c]AionValueId,
    out_indices: [*c]AionValueId,
) callconv(.c) AionStatus {
    beginCall("builder_topk");
    return endCall(builderTopk(b_opt, x, k, axis, largest, out_values, out_indices));
}

fn builderTopk(
    b_opt: ?*AionBuilder,
    x: AionValueId,
    k: usize,
    axis: i32,
    largest: u8,
    out_values: [*c]AionValueId,
    out_indices: [*c]AionValueId,
) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    if (out_values == null or out_indices == null) return .AION_INVALID_ARGUMENT;
    const top = b.builder.topk(vref(x), k, axis, largest != 0) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    out_values[0] = top.values.value;
    out_indices[0] = top.indices.value;
    return .AION_OK;
}

pub export fn aion_builder_loop(
    b_opt: ?*AionBuilder,
    carried_ptr: [*c]const AionValueId,
    carried_len: usize,
    body_region: AionRegionId,
    trip: usize,
    cond_carry: usize,
    has_cond_carry: u8,
    check_before: u8,
    out_values: [*c]AionValueId,
) callconv(.c) AionStatus {
    beginCall("builder_loop");
    return endCall(builderLoop(b_opt, carried_ptr, carried_len, body_region, trip, cond_carry, has_cond_carry, check_before, out_values));
}

fn builderLoop(
    b_opt: ?*AionBuilder,
    carried_ptr: [*c]const AionValueId,
    carried_len: usize,
    body_region: AionRegionId,
    trip: usize,
    cond_carry: usize,
    has_cond_carry: u8,
    check_before: u8,
    out_values: [*c]AionValueId,
) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    if (carried_ptr == null or out_values == null) return .AION_INVALID_ARGUMENT;
    if (carried_len == 0 or carried_len > 16) return fail(.AION_INVALID_ARGUMENT, "1 to 16 carried values, not {d}", .{carried_len});

    var inits: [16]api.TensorRef = undefined;
    var outs: [16]api.TensorRef = undefined;
    var i: usize = 0;
    while (i < carried_len) : (i += 1) inits[i] = vref(carried_ptr[i]);

    const cc: ?usize = if (has_cond_carry != 0) cond_carry else null;
    b.builder.loopMulti(inits[0..carried_len], body_region, trip, cc, check_before != 0, outs[0..carried_len]) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    i = 0;
    while (i < carried_len) : (i += 1) out_values[i] = outs[i].value;
    return .AION_OK;
}

pub export fn aion_builder_mark_output(b_opt: ?*AionBuilder, value: AionValueId, name: ?[*:0]const u8) callconv(.c) AionStatus {
    beginCall("builder_mark_output");
    return endCall(builderMarkOutput(b_opt, value, name));
}

fn builderMarkOutput(b_opt: ?*AionBuilder, value: AionValueId, name: ?[*:0]const u8) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    if (name == null) return .AION_INVALID_ARGUMENT;
    // Attach the name so `compile` (which reads names off the builder) sees it,
    // and record a NamedTensorRef (reusing the builder's duped name) for export.
    _ = b.builder.name(vref(value), std.mem.span(name.?)) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    const stored = b.builder.valueName(vref(value)) orelse {
        setLastError(error.InvalidArgument);
        return .AION_INTERNAL_ERROR;
    };
    b.outputs.append(b.alloc(), .{ .name = stored, .tensor = vref(value) }) catch {
        setLastError(error.OutOfMemory);
        return .AION_OUT_OF_MEMORY;
    };
    return .AION_OK;
}

/// Forget every output marked so far.
///
/// `mark_output` accumulates, so without this "compile exactly these outputs" is
/// not expressible: a second compile of the same builder carries the first one's
/// outputs too. Callers that pass an explicit output set clear first, which is
/// also what lets a single value be compiled and evaluated on a builder that is
/// still being authored.
pub export fn aion_builder_clear_outputs(b_opt: ?*AionBuilder) callconv(.c) AionStatus {
    beginCall("builder_clear_outputs");
    return endCall(builderClearOutputs(b_opt));
}

fn builderClearOutputs(b_opt: ?*AionBuilder) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    b.outputs.clearRetainingCapacity();
    return .AION_OK;
}

pub export fn aion_builder_add_output_alias(b_opt: ?*AionBuilder, input_value: AionValueId, output_value: AionValueId) callconv(.c) AionStatus {
    beginCall("builder_add_output_alias");
    return endCall(builderAddOutputAlias(b_opt, input_value, output_value));
}

fn builderAddOutputAlias(b_opt: ?*AionBuilder, input_value: AionValueId, output_value: AionValueId) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    b.aliases.append(b.alloc(), .{ .input = vref(input_value), .output = vref(output_value) }) catch {
        setLastError(error.OutOfMemory);
        return .AION_OUT_OF_MEMORY;
    };
    return .AION_OK;
}

pub export fn aion_builder_add_input_role(
    b_opt: ?*AionBuilder,
    value: AionValueId,
    kind: AionInputRoleKind,
    axis: i32,
    has_axis: u8,
    capacity_symbol: ?[*:0]const u8,
    zero_init: u8,
    allow_growable: u8,
    retained_history_tokens: u32,
) callconv(.c) AionStatus {
    beginCall("builder_add_input_role");
    return endCall(builderAddInputRole(b_opt, value, kind, axis, has_axis, capacity_symbol, zero_init, allow_growable, retained_history_tokens));
}

fn builderAddInputRole(
    b_opt: ?*AionBuilder,
    value: AionValueId,
    kind: AionInputRoleKind,
    axis: i32,
    has_axis: u8,
    capacity_symbol: ?[*:0]const u8,
    zero_init: u8,
    allow_growable: u8,
    retained_history_tokens: u32,
) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    const sym: ?[]const u8 = if (capacity_symbol) |s| (b.dupeStr(std.mem.span(s)) catch {
        setLastError(error.OutOfMemory);
        return .AION_OUT_OF_MEMORY;
    }) else null;
    b.roles.append(b.alloc(), .{
        .input = vref(value),
        .kind = roleKindFromC(kind),
        .axis = if (has_axis != 0) @as(u8, @intCast(axis)) else null,
        .capacity_symbol = sym,
        .zero_init = zero_init != 0,
        .allow_growable = allow_growable != 0,
        .retained_history_tokens = retained_history_tokens,
    }) catch {
        setLastError(error.OutOfMemory);
        return .AION_OUT_OF_MEMORY;
    };
    return .AION_OK;
}

pub export fn aion_builder_add_dim_symbol(b_opt: ?*AionBuilder, value: AionValueId, axis: usize, name: ?[*:0]const u8) callconv(.c) AionStatus {
    beginCall("builder_add_dim_symbol");
    return endCall(builderAddDimSymbol(b_opt, value, axis, name));
}

fn builderAddDimSymbol(b_opt: ?*AionBuilder, value: AionValueId, axis: usize, name: ?[*:0]const u8) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    if (name == null) return .AION_INVALID_ARGUMENT;
    // The builder owns the declaration (and dupes the name into its graph arena).
    b.builder.symbolicDim(vref(value), axis, std.mem.span(name.?)) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    return .AION_OK;
}

pub export fn aion_builder_add_metadata(b_opt: ?*AionBuilder, key: ?[*:0]const u8, value: ?[*:0]const u8) callconv(.c) AionStatus {
    beginCall("builder_add_metadata");
    return endCall(builderAddMetadata(b_opt, key, value));
}

fn builderAddMetadata(b_opt: ?*AionBuilder, key: ?[*:0]const u8, value: ?[*:0]const u8) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    if (key == null or value == null) return .AION_INVALID_ARGUMENT;
    const k = b.dupeStr(std.mem.span(key.?)) catch return .AION_OUT_OF_MEMORY;
    const v = b.dupeStr(std.mem.span(value.?)) catch return .AION_OUT_OF_MEMORY;
    b.metadata.append(b.alloc(), .{ .key = k, .value = v }) catch {
        setLastError(error.OutOfMemory);
        return .AION_OUT_OF_MEMORY;
    };
    return .AION_OK;
}

/// Collect the accumulated bare output refs (for `compile`). Caller frees.
fn collectOutputRefs(b: *AionBuilder) ![]api.TensorRef {
    const refs = try b.alloc().alloc(api.TensorRef, b.outputs.items.len);
    for (b.outputs.items, 0..) |o, i| refs[i] = o.tensor;
    return refs;
}

pub export fn aion_builder_compile(
    b_opt: ?*AionBuilder,
    device_kind: AionDeviceKind,
    device_index: u32,
    out_model: ?*?*AionModel,
) callconv(.c) AionStatus {
    beginCall("builder_compile");
    return endCall(builderCompile(b_opt, device_kind, device_index, out_model));
}

fn builderCompile(
    b_opt: ?*AionBuilder,
    device_kind: AionDeviceKind,
    device_index: u32,
    out_model: ?*?*AionModel,
) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    const ctx = b.owner;
    if (out_model == null) return .AION_INVALID_ARGUMENT;
    out_model.?.* = null;
    if (b.outputs.items.len == 0) return fail(.AION_INVALID_ARGUMENT, "no outputs marked", .{});

    const refs = collectOutputRefs(b) catch {
        setLastError(error.OutOfMemory);
        return .AION_OUT_OF_MEMORY;
    };
    defer b.alloc().free(refs);

    // Symbolic dims are declared on the builder (`symbolicDim`) and read there.
    // A compile, so no `metadata`: which passes ran and what the file records are
    // different questions (see `CompileOptions`).
    const opts: api.CompileOptions = .{
        .output_aliases = b.aliases.items,
        .input_roles = b.roles.items,
    };
    const model = ctx.ctx.compileOn(deviceFromC(device_kind, device_index), &b.builder, refs, opts) catch |e| {
        setLastError(e);
        return mapError(e);
    };

    return newModelHandle(ctx, model, out_model.?);
}

fn builderExportImpl(b: *AionBuilder, path: ?[*:0]const u8, absolute: bool) AionStatus {
    const ctx = b.owner;
    if (path == null) return .AION_INVALID_ARGUMENT;
    if (b.outputs.items.len == 0) return fail(.AION_INVALID_ARGUMENT, "no outputs marked", .{});

    const opts: api.ExportModelOptions = .{
        .metadata = b.metadata.items,
        .output_aliases = b.aliases.items,
        .input_roles = b.roles.items,
    };
    const p: []const u8 = std.mem.span(path.?);
    (if (absolute)
        ctx.ctx.exportModelPathAbsolute(p, &b.builder, b.outputs.items, opts)
    else
        ctx.ctx.exportModelPath(p, &b.builder, b.outputs.items, opts)) catch |e| {
        setLastError(e);
        return mapError(e);
    };
    return .AION_OK;
}

pub export fn aion_builder_export_path(b_opt: ?*AionBuilder, path: ?[*:0]const u8) callconv(.c) AionStatus {
    beginCall("builder_export_path");
    return endCall(builderExportPath(b_opt, path));
}

fn builderExportPath(b_opt: ?*AionBuilder, path: ?[*:0]const u8) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    return builderExportImpl(b, path, false);
}

pub export fn aion_builder_export_path_absolute(b_opt: ?*AionBuilder, path: ?[*:0]const u8) callconv(.c) AionStatus {
    beginCall("builder_export_path_absolute");
    return endCall(builderExportPathAbsolute(b_opt, path));
}

fn builderExportPathAbsolute(b_opt: ?*AionBuilder, path: ?[*:0]const u8) AionStatus {
    const b: *AionBuilder = b_opt orelse return .AION_INVALID_ARGUMENT;
    const owner = b.owner;
    owner.enter();
    defer owner.leave();
    return builderExportImpl(b, path, true);
}

comptime {
    // Ensure these names stay in sync with the package errors we map.
    _ = pkg_types.PackageError;
}

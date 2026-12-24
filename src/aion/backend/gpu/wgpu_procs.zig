// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
//! The table of every wgpu-native function the GPU backend calls, and the one
//! way to fill it from linked symbols.
//!
//! Two compilations share this file: the core (`wgpu.zig`, which owns the live
//! table) and the archive's separate `aion_wgpu_linked` object (`wgpu_linked.zig`),
//! which hands a linked table to the core across a C call. `Procs` is therefore an
//! `extern struct`, so both objects agree on its layout.

const c = @import("wgpu");

/// One field per wgpu function, typed straight from the translate-c'd signature
/// so call sites stay type-checked. Calling a wgpu function that is not a field
/// here is a compile error, which keeps the set exhaustive by construction.
pub const Procs = extern struct {
    wgpuAdapterGetCooperativeMatrixProperties: *const @TypeOf(c.wgpuAdapterGetCooperativeMatrixProperties),
    wgpuAdapterGetInfo: *const @TypeOf(c.wgpuAdapterGetInfo),
    wgpuAdapterGetLimits: *const @TypeOf(c.wgpuAdapterGetLimits),
    wgpuAdapterHasFeature: *const @TypeOf(c.wgpuAdapterHasFeature),
    wgpuAdapterInfoFreeMembers: *const @TypeOf(c.wgpuAdapterInfoFreeMembers),
    wgpuAdapterRelease: *const @TypeOf(c.wgpuAdapterRelease),
    wgpuAdapterRequestDevice: *const @TypeOf(c.wgpuAdapterRequestDevice),
    wgpuBindGroupLayoutRelease: *const @TypeOf(c.wgpuBindGroupLayoutRelease),
    wgpuBindGroupRelease: *const @TypeOf(c.wgpuBindGroupRelease),
    wgpuBufferAddRef: *const @TypeOf(c.wgpuBufferAddRef),
    wgpuBufferGetConstMappedRange: *const @TypeOf(c.wgpuBufferGetConstMappedRange),
    wgpuBufferMapAsync: *const @TypeOf(c.wgpuBufferMapAsync),
    wgpuBufferRelease: *const @TypeOf(c.wgpuBufferRelease),
    wgpuBufferUnmap: *const @TypeOf(c.wgpuBufferUnmap),
    wgpuCommandBufferRelease: *const @TypeOf(c.wgpuCommandBufferRelease),
    wgpuCommandEncoderBeginComputePass: *const @TypeOf(c.wgpuCommandEncoderBeginComputePass),
    wgpuCommandEncoderCopyBufferToBuffer: *const @TypeOf(c.wgpuCommandEncoderCopyBufferToBuffer),
    wgpuCommandEncoderFinish: *const @TypeOf(c.wgpuCommandEncoderFinish),
    wgpuCommandEncoderRelease: *const @TypeOf(c.wgpuCommandEncoderRelease),
    wgpuCommandEncoderResolveQuerySet: *const @TypeOf(c.wgpuCommandEncoderResolveQuerySet),
    wgpuComputePassEncoderDispatchWorkgroups: *const @TypeOf(c.wgpuComputePassEncoderDispatchWorkgroups),
    wgpuComputePassEncoderEnd: *const @TypeOf(c.wgpuComputePassEncoderEnd),
    wgpuComputePassEncoderRelease: *const @TypeOf(c.wgpuComputePassEncoderRelease),
    wgpuComputePassEncoderSetBindGroup: *const @TypeOf(c.wgpuComputePassEncoderSetBindGroup),
    wgpuComputePassEncoderSetPipeline: *const @TypeOf(c.wgpuComputePassEncoderSetPipeline),
    wgpuComputePipelineGetBindGroupLayout: *const @TypeOf(c.wgpuComputePipelineGetBindGroupLayout),
    wgpuComputePipelineRelease: *const @TypeOf(c.wgpuComputePipelineRelease),
    wgpuCreateInstance: *const @TypeOf(c.wgpuCreateInstance),
    wgpuDeviceCreateBindGroup: *const @TypeOf(c.wgpuDeviceCreateBindGroup),
    wgpuDeviceCreateBuffer: *const @TypeOf(c.wgpuDeviceCreateBuffer),
    wgpuDeviceCreateCommandEncoder: *const @TypeOf(c.wgpuDeviceCreateCommandEncoder),
    wgpuDeviceCreateComputePipeline: *const @TypeOf(c.wgpuDeviceCreateComputePipeline),
    wgpuDeviceCreateQuerySet: *const @TypeOf(c.wgpuDeviceCreateQuerySet),
    wgpuDeviceCreateShaderModuleTrusted: *const @TypeOf(c.wgpuDeviceCreateShaderModuleTrusted),
    wgpuDeviceGetLimits: *const @TypeOf(c.wgpuDeviceGetLimits),
    wgpuDeviceGetQueue: *const @TypeOf(c.wgpuDeviceGetQueue),
    wgpuDevicePoll: *const @TypeOf(c.wgpuDevicePoll),
    wgpuDeviceRelease: *const @TypeOf(c.wgpuDeviceRelease),
    wgpuInstanceEnumerateAdapters: *const @TypeOf(c.wgpuInstanceEnumerateAdapters),
    wgpuInstanceProcessEvents: *const @TypeOf(c.wgpuInstanceProcessEvents),
    wgpuInstanceRelease: *const @TypeOf(c.wgpuInstanceRelease),
    wgpuInstanceRequestAdapter: *const @TypeOf(c.wgpuInstanceRequestAdapter),
    wgpuQuerySetRelease: *const @TypeOf(c.wgpuQuerySetRelease),
    wgpuQueueGetTimestampPeriod: *const @TypeOf(c.wgpuQueueGetTimestampPeriod),
    wgpuQueueOnSubmittedWorkDone: *const @TypeOf(c.wgpuQueueOnSubmittedWorkDone),
    wgpuQueueRelease: *const @TypeOf(c.wgpuQueueRelease),
    wgpuQueueSubmit: *const @TypeOf(c.wgpuQueueSubmit),
    wgpuQueueWriteBuffer: *const @TypeOf(c.wgpuQueueWriteBuffer),
    wgpuSetLogCallback: *const @TypeOf(c.wgpuSetLogCallback),
    wgpuSetLogLevel: *const @TypeOf(c.wgpuSetLogLevel),
    wgpuShaderModuleRelease: *const @TypeOf(c.wgpuShaderModuleRelease),
};

/// The table filled from the linked wgpu-native symbols. Only code that calls this
/// references wgpu at link time, so a host that never asks for it never needs the
/// library (Zig compiles a function only once something references it).
pub fn linked() Procs {
    var p: Procs = undefined;
    inline for (@typeInfo(Procs).@"struct".field_names) |name| {
        @field(p, name) = &@field(c, name);
    }
    return p;
}

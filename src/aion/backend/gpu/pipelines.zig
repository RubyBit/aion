// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
//! Shader-module + compute-pipeline cache for the GPU backend.
//!
//! This is the GPU analogue of the CPU backend's kernel registry: a `KernelDesc`
//! names a WGSL source blob (embedded at comptime), and `Pipelines` lazily builds
//! and caches the GPU objects derived from it — one `WGPUShaderModule` per kernel,
//! and a `{pipeline, bind-group-layout}` pair per (kernel, entry point). Entry
//! names may repeat across kernels (elementwise.wgsl and elementwise_i32.wgsl
//! both export `add`), so the pipeline cache keys on the composite.
//!
//! Pipelines are created with an auto-derived layout; we cache
//! `getBindGroupLayout(0)` alongside each pipeline so the layout is reflected
//! exactly once (at first use) rather than on every dispatch — the per-dispatch
//! reflection the v0 backend did.
//!
//! Modules are compiled without wgpu's shader runtime checks: these are the
//! backend's own kernels, whose indices the executors bound before dispatch, not
//! untrusted shaders. The checks wrap every buffer and shared-memory access in a
//! bounds clamp and every loop in a termination counter, and cost ~8% of a q8
//! prefill on an M5 (Gemma-4 E2B and Llama-1B alike; a fused GEMM ran as fast as
//! llama.cpp's hand-written Metal one only without them). `AION_GPU_SHADER_CHECKS=1`
//! puts them back, for chasing an out-of-bounds access.

const std = @import("std");
const wgpu = @import("wgpu.zig");
const env = @import("../../env.zig");

const c = wgpu.c;
const fns = wgpu.fns; // runtime wgpu dispatch table (functions)

/// A WGSL kernel: a name (cache key for its module) and its embedded source.
pub const KernelDesc = struct {
    name: []const u8,
    wgsl: []const u8,
};

/// One kernel source for f32 and f16 operands: it calls their type in memory `Elem`.
pub const FloatKernel = struct {
    f32: KernelDesc,
    f16: KernelDesc,

    pub fn init(comptime name: []const u8, comptime wgsl: []const u8) FloatKernel {
        return .{
            .f32 = .{ .name = name ++ "_f32", .wgsl = "alias Elem = f32;\n" ++ wgsl },
            .f16 = .{ .name = name ++ "_f16", .wgsl = "enable f16;\nalias Elem = f16;\n" ++ wgsl },
        };
    }
};

/// A built pipeline plus its (cached) bind-group layout.
pub const Built = struct {
    pipeline: c.WGPUComputePipeline,
    bgl: c.WGPUBindGroupLayout,
    /// Stable profiler identity. Both slices outlive the pipeline cache: kernel
    /// names are static, and generated entry names live in the executor arena.
    kernel_name: []const u8,
    entry_name: []const u8,
};

pub const Pipelines = struct {
    gpu: *wgpu.Gpu,
    allocator: std.mem.Allocator,
    modules: std.hash_map.String(c.WGPUShaderModule) = .empty, // key: kernel name
    entries: std.hash_map.String(Built) = .empty, // key: "<kernel>\x00<entry>" (owned)
    /// The runtime checks modules are compiled with (see the module doc).
    checks: c.WGPUShaderRuntimeChecks,
    /// Names and sources of the kernels generated at run time (`getGenerated`),
    /// which the module and entry caches borrow.
    generated: std.ArrayList([]const u8) = .empty,
    /// Concurrent runs record on different threads and share these caches.
    mutex: std.Io.Mutex = .init,

    const Self = @This();

    pub fn init(allocator: std.mem.Allocator, gpu: *wgpu.Gpu) Self {
        return .{
            .gpu = gpu,
            .allocator = allocator,
            .checks = if (env.flagEnabled("AION_GPU_SHADER_CHECKS"))
                c.WGPUShaderRuntimeChecks_BoundsChecks | c.WGPUShaderRuntimeChecks_ForceLoopBounding
            else
                c.WGPUShaderRuntimeChecks_None,
        };
    }

    pub fn deinit(self: *Self) void {
        var eit = self.entries.iterator();
        while (eit.next()) |e| {
            fns.wgpuBindGroupLayoutRelease(e.value_ptr.bgl);
            fns.wgpuComputePipelineRelease(e.value_ptr.pipeline);
            self.allocator.free(e.key_ptr.*);
        }
        self.entries.deinit(self.allocator);
        var mit = self.modules.valueIterator();
        while (mit.next()) |m| fns.wgpuShaderModuleRelease(m.*);
        self.modules.deinit(self.allocator);
        for (self.generated.items) |bytes| self.allocator.free(bytes);
        self.generated.deinit(self.allocator);
        self.* = undefined;
    }

    fn moduleFor(self: *Self, kernel: KernelDesc) error{ExecutionFailed}!c.WGPUShaderModule {
        if (self.modules.get(kernel.name)) |m| return m;
        var w: c.WGPUShaderSourceWGSL = std.mem.zeroes(c.WGPUShaderSourceWGSL);
        w.chain.sType = c.WGPUSType_ShaderSourceWGSL;
        w.code = wgpu.strv(kernel.wgsl);
        var smd: c.WGPUShaderModuleDescriptor = std.mem.zeroes(c.WGPUShaderModuleDescriptor);
        smd.nextInChain = &w.chain;
        const m = fns.wgpuDeviceCreateShaderModuleTrusted(self.gpu.device, &smd, self.checks) orelse return error.ExecutionFailed;
        self.modules.put(self.allocator, kernel.name, m) catch return error.ExecutionFailed;
        return m;
    }

    /// Get-or-build the pipeline + bind-group layout for `entry` in `kernel`.
    pub fn get(self: *Self, kernel: KernelDesc, entry: [:0]const u8) error{ExecutionFailed}!Built {
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);
        return self.getLocked(kernel, entry);
    }

    /// Get-or-build entry `entry` of a kernel generated at run time, named `name`.
    /// `source.render(allocator)` writes its WGSL, and runs only the first time the
    /// name is asked for; the cache keeps its own copies of the name and source.
    pub fn getGenerated(self: *Self, name: []const u8, entry: [:0]const u8, source: anytype) error{ExecutionFailed}!Built {
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);
        if (self.modules.getKey(name)) |owned| return self.getLocked(.{ .name = owned, .wgsl = "" }, entry);

        self.generated.ensureUnusedCapacity(self.allocator, 2) catch return error.ExecutionFailed;
        const owned_name = self.allocator.dupe(u8, name) catch return error.ExecutionFailed;
        self.generated.appendAssumeCapacity(owned_name);
        const wgsl = source.render(self.allocator) catch return error.ExecutionFailed;
        self.generated.appendAssumeCapacity(wgsl);
        return self.getLocked(.{ .name = owned_name, .wgsl = wgsl }, entry);
    }

    fn getLocked(self: *Self, kernel: KernelDesc, entry: [:0]const u8) error{ExecutionFailed}!Built {
        var key_buf: [128]u8 = undefined;
        const key = std.fmt.bufPrint(&key_buf, "{s}\x00{s}", .{ kernel.name, entry }) catch return error.ExecutionFailed;
        if (self.entries.get(key)) |b| return b;
        const module = try self.moduleFor(kernel);

        var cpd: c.WGPUComputePipelineDescriptor = std.mem.zeroes(c.WGPUComputePipelineDescriptor);
        cpd.compute.module = module;
        cpd.compute.entryPoint = wgpu.strv(entry);
        const pipeline = fns.wgpuDeviceCreateComputePipeline(self.gpu.device, &cpd) orelse return error.ExecutionFailed;

        // Reflect the auto-derived layout once and cache it.
        const bgl = fns.wgpuComputePipelineGetBindGroupLayout(pipeline, 0) orelse {
            fns.wgpuComputePipelineRelease(pipeline);
            return error.ExecutionFailed;
        };
        const built: Built = .{ .pipeline = pipeline, .bgl = bgl, .kernel_name = kernel.name, .entry_name = entry };
        const owned_key = self.allocator.dupe(u8, key) catch {
            fns.wgpuBindGroupLayoutRelease(bgl);
            fns.wgpuComputePipelineRelease(pipeline);
            return error.ExecutionFailed;
        };
        self.entries.put(self.allocator, owned_key, built) catch {
            self.allocator.free(owned_key);
            fns.wgpuBindGroupLayoutRelease(bgl);
            fns.wgpuComputePipelineRelease(pipeline);
            return error.ExecutionFailed;
        };
        return built;
    }
};

// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
//! `GpuBackend` -- the WebGPU (wgpu-native) implementation of `aion.backend.Backend`.
//!
//! In-tree but feature-gated: these files are part of the `aion` module, but
//! root.zig only `@import`s them when `build_options.enable_gpu` is true (set by
//! `-Dgpu`). When off, the gpu code is never analyzed, so wgpu isn't fetched or
//! linked -- Rust's `#[cfg(feature = "gpu")]` equivalent. The application builds
//! a `GpuBackend` (via `aion.gpu`) and drives it through its `.backend()` vtable
//! handle: `gb.backend().executeProgram(prog, store)`.
//!
//! Execution model:
//!   - Every tensor has one physical placement. Model preparation migrates GPU
//!     values before execution; the executor has no host-staging fallback.
//!   - Transfers are explicit executable steps. Host control reads can only see
//!     CPU mirrors produced by those steps, while kernels only see device buffers.
//!   - A lookup the compiler placed on the host runs the CPU kernel on host
//!     values; its rows reach the device through a transfer like any other.
//!   - Each `executeProgram` records dispatches into a `Frame` and submits once
//!     except where an explicit control transfer requires synchronization.
//!   - WGSL kernels are cached via `Pipelines` (module per kernel, pipeline +
//!     bind-group layout per entry point -- reflected once, not per dispatch).
//!
//! Kernel coverage: ElemwiseBinary, Unary,
//! broadcast-aware elementwise binary, Copy (buffer-to-buffer, dtype-agnostic),
//! MatMul (rank-2, autotuned register-blocked GEMM), MatMulNT
//! (q8_0/f32 weights: GEMV for M==1, dequant + f32 GEMM for M>1), Softmax /
//! RMSNorm / LayerNorm / ReduceAll / ReduceAxis (row-wise, last axis),
//! GatherRows / RoPE1D / SequenceAppend / Cast (decode data
//! movement), Attention (GQA over f32/f16 k/v, positions/end read
//! on-device when present), Conv1D /
//! Conv2D (direct kernel). Everything else returns `error.Unsupported`.

const std = @import("std");

// In-tree: relative imports into the aion module (no `@import("aion")`), gated
// into the build only when `-Dgpu` is set (see root.zig). `wgpu` is the one
// genuine module import (the translate-c'd C bindings).
pub const wgpu = @import("wgpu.zig"); // re-exported so apps reach Gpu/Options/c
const wgpu_dm = @import("device_memory.zig");
const pipelines_mod = @import("pipelines.zig");
const context = @import("context.zig");
const diagnostic = @import("../../diagnostic.zig");
const simple_ops = @import("exec/simple_ops.zig");
const rowwise = @import("exec/rowwise.zig");
const decode_ops = @import("exec/decode_ops.zig");
const attention_exec = @import("exec/attention.zig");
const conv_exec = @import("exec/conv.zig");
const lstm_exec = @import("exec/lstm.zig");
const fft_ops = @import("exec/fft_ops.zig");
const view_ops = @import("exec/view_ops.zig");
const autotune = @import("autotune.zig");
const matmul_exec = @import("exec/matmul.zig");
const matmul_nt = @import("exec/matmul_nt.zig");
/// Their config menus, for tests that pin each config (`autotune.Tuner.pinned`).
pub const matmul_q8_mx = @import("exec/matmul_q8_mx.zig");
pub const matmul_q8_mx16 = @import("exec/matmul_q8_mx16.zig");
const frame_mod = @import("frame.zig");
const timestamp_profile = @import("timestamp_profile.zig");
const TimestampProfiler = timestamp_profile.TimestampProfiler;
const backend_mod = @import("../backend.zig");
const host_gather = @import("../cpu/exec/gather.zig");
const types = @import("../types.zig");
const executable = @import("../../runtime/executable.zig");
const tensor_store_mod = @import("../../runtime/tensor_store.zig");
const device_store_mod = @import("../../runtime/device_store.zig");
const thread_pool_mod = @import("../../runtime/thread_pool.zig");
const profile_mod = @import("../../profile.zig");
const env_util = @import("../../env.zig");

const c = wgpu.c;
const fns = wgpu.fns; // runtime wgpu dispatch table (functions)

const Backend = backend_mod.Backend;
const Session = backend_mod.Session;
const ExecuteProgramError = backend_mod.ExecuteProgramError;
const BackendKind = types.BackendKind;
const BackendCaps = types.BackendCaps;
const ExecutableProgram = executable.ExecutableProgram;
const TensorStore = tensor_store_mod.TensorStore;
const TensorId = tensor_store_mod.TensorId;
const TensorMeta = tensor_store_mod.TensorMeta;
const Frame = frame_mod.Frame;

pub const GpuBackend = struct {
    /// The row grouping this backend's NT q8 kernel reads (see `types.QuantBlockOrder`).
    pub const quant_block_order = matmul_nt.block_order;

    allocator: std.mem.Allocator,
    gpu: *wgpu.Gpu,
    devmem: wgpu_dm.WgpuDeviceMemory,
    pipes: pipelines_mod.Pipelines,

    /// Matmul executor: the kernel menus a GEMM or conv chooses from.
    matmul: matmul_exec.Matmul,

    /// The kernel choices timed on this device so far (see `autotune.zig`).
    tune: autotune.Tuner,

    /// Steps recorded between submits. Submitting does not wait: the GPU starts
    /// on early chunks while the CPU records later ones, overlapping the record
    /// cost with execution. 32 was swept on device against 8/16/64/128/unbounded:
    /// larger chunks lose the overlap and smaller ones submit too often.
    submit_chunk: usize = 32,

    /// MatMulNT executor (q8_0/f32 weights): GEMV for M==1; for M>1 the rows-B
    /// GEMM (f32), or dequant-to-scratch + the f32 GEMM (q8_0). Its scratch is the
    /// running program's (see `GpuRun`).
    nt: matmul_nt.MatmulNt = .{},

    /// Pool for parallelizing the D2H readback host memcpy (the mapped-staging ->
    /// host-tensor copy is ~half the readback cost on large outputs). Owned here;
    /// `devmem.pool` points at it. Null when only one hardware thread is available.
    pool: ?thread_pool_mod.ThreadPool = null,

    /// Internal counter used only to apply the profiler's skip/count window.
    profile_invocations: std.atomic.Value(u64) = .init(0),
    profile_config: profile_mod.Config,

    const Self = @This();

    /// D2H memcpy is memory-bandwidth bound; a few threads saturate it. Cap low so
    /// we don't spin up a big pool the GPU backend otherwise doesn't need.
    const D2H_MAX_THREADS: usize = 4;

    pub fn init(allocator: std.mem.Allocator, gpu: *wgpu.Gpu) Self {
        var self: Self = .{
            .allocator = allocator,
            .gpu = gpu,
            .devmem = wgpu_dm.WgpuDeviceMemory.init(allocator, gpu),
            .pipes = pipelines_mod.Pipelines.init(allocator, gpu),
            .matmul = matmul_exec.Matmul.init(allocator),
            .tune = autotune.Tuner.init(allocator),
            .profile_config = profile_mod.Config.fromEnv(),
        };
        const hw = std.Thread.getCpuCount() catch 1;
        const n = @max(@as(usize, 1), @min(hw, D2H_MAX_THREADS));
        if (n > 1) {
            if (thread_pool_mod.ThreadPool.init(allocator, .{ .thread_count = n })) |p| {
                self.pool = p;
            } else |_| {}
        }
        return self;
    }

    pub fn deinit(self: *Self) void {
        self.matmul.deinit();
        self.tune.deinit();
        self.pipes.deinit();
        self.devmem.deinit();
        if (self.pool) |*p| p.deinit();
        self.* = undefined;
    }

    pub fn backend(self: *Self) Backend {
        return .{ .ctx = @ptrCast(self), .vtable = &vtable };
    }

    /// Block until all submitted GPU work has completed. Benchmarks call this
    /// once after a batch of un-read runs to time pure compute — `execute` never
    /// reads outputs back, so not calling `outputTensor` is what excludes D2H.
    pub fn sync(self: *Self) void {
        _ = fns.wgpuDevicePoll(self.gpu.device, 1, null);
    }

    /// Build a session; each `execute` names an already-placed store. GPU operation
    /// code receives only opaque device buffers; host values are reachable solely
    /// through explicit transfer/control paths.
    pub fn createSession(self: *Self) tensor_store_mod.StoreError!Session {
        // Wire the D2H memcpy pool now that `self` is at its final address (the
        // backend is passed by pointer through the vtable). Idempotent.
        self.devmem.pool = if (self.pool) |*p| p else null;
        const s = self.allocator.create(GpuSession) catch return error.OutOfMemory;
        s.* = .{ .gb = self, .own = .init(self) };
        return .{ .ctx = @ptrCast(s), .vtable = &GpuSession.session_vtable };
    }

    fn createSessionImpl(ctx: *anyopaque) tensor_store_mod.StoreError!Session {
        const self: *Self = @ptrCast(@alignCast(ctx));
        return self.createSession();
    }

    /// One plan instance's execution state (see `backend.Run`): what recording one
    /// program into one frame's buffers keeps between runs. Its uniforms and bind
    /// groups are built for that frame's buffers once and replayed; its scratch
    /// grows to the program's widest need. Nothing here is shared, so runs on
    /// different `GpuRun`s record at the same time; the queue orders their work.
    pub const GpuRun = struct {
        gb: *Self,
        /// The store the current `execute` runs against.
        host: TensorStore = undefined,
        /// Reused per-dispatch uniform buffers (see `frame.UniformPool`): cuts the
        /// ~700 create/release driver calls a decode step would otherwise pay.
        uniform_pool: frame_mod.UniformPool,
        /// Reused per-dispatch bind groups + uniforms (see `frame.BindGroupCache`):
        /// the decode program is identical each step, so bind groups are built
        /// once and replayed, removing the dominant CPU record cost.
        bind_cache: frame_mod.BindGroupCache,
        scratch: context.ScratchPool = .{},
        dq_scratch: context.ScratchPool = .{},
        nt_scratch: context.ScratchPool = .{},

        fn init(gb: *Self) GpuRun {
            return .{
                .gb = gb,
                .uniform_pool = .{ .gpu = gb.gpu, .allocator = gb.allocator },
                .bind_cache = .{ .gpu = gb.gpu, .allocator = gb.allocator },
            };
        }

        fn deinitState(self: *GpuRun) void {
            self.uniform_pool.deinit();
            self.bind_cache.deinit();
            self.scratch.deinit();
            self.dq_scratch.deinit();
            self.nt_scratch.deinit();
        }

        fn run(self: *GpuRun) backend_mod.Run {
            return .{ .ctx = @ptrCast(self), .vtable = &run_vtable };
        }

        fn execute(ctx: *anyopaque, prog: *const ExecutableProgram, store: TensorStore) ExecuteProgramError!void {
            const s: *GpuRun = @ptrCast(@alignCast(ctx));
            s.host = store;
            return s.gb.runProgram(s, prog);
        }

        fn deviceMeta(ctx: *anyopaque, id: TensorId) tensor_store_mod.StoreError!TensorMeta {
            const s: *GpuRun = @ptrCast(@alignCast(ctx));
            return s.host.meta(id);
        }

        fn deviceAcquire(ctx: *anyopaque, id: TensorId, chunk: usize) tensor_store_mod.StoreError!device_store_mod.Chunk {
            const s: *GpuRun = @ptrCast(@alignCast(ctx));
            const ref = (try s.host.deviceChunk(id, chunk)) orelse return error.InvalidArgument;
            return .{ .handle = ref.handle, .offset = 0, .len = ref.len, .rows = ref.rows };
        }

        fn deviceRelease(_: *anyopaque, _: usize) void {}

        fn sequenceCachePolicyInfo(ctx: *anyopaque, id: TensorId) tensor_store_mod.SequenceCachePolicyInfo {
            const s: *GpuRun = @ptrCast(@alignCast(ctx));
            return s.host.sequenceCachePolicyInfo(id);
        }

        fn mapSequenceStep(ctx: *anyopaque, id: TensorId, logical: usize, capacity: usize) tensor_store_mod.StoreError!usize {
            const s: *GpuRun = @ptrCast(@alignCast(ctx));
            return s.host.mapSequenceStep(id, logical, capacity);
        }

        fn deviceStore(s: *GpuRun) device_store_mod.DeviceStore {
            return .{ .ctx = @ptrCast(s), .vtable = &device_vtable };
        }

        /// Wait for submitted work, then drop the bind groups: they hold the
        /// frame's buffers, which are about to be freed.
        fn retireResources(ctx: *anyopaque) void {
            const s: *GpuRun = @ptrCast(@alignCast(ctx));
            _ = fns.wgpuDevicePoll(s.gb.gpu.device, 1, null);
            s.bind_cache.clear();
        }

        fn destroy(ctx: *anyopaque) void {
            const s: *GpuRun = @ptrCast(@alignCast(ctx));
            s.deinitState();
            s.gb.allocator.destroy(s);
        }

        const device_vtable = device_store_mod.DeviceStore.VTable{
            .meta = deviceMeta,
            .acquireConst = deviceAcquire,
            .acquireMut = deviceAcquire,
            .releaseConst = deviceRelease,
            .releaseMut = deviceRelease,
            .sequenceCachePolicyInfo = sequenceCachePolicyInfo,
            .mapSequenceStep = mapSequenceStep,
        };

        const run_vtable = backend_mod.Run.VTable{
            .execute = execute,
            .retireResources = retireResources,
            .deinit = destroy,
        };
    };

    /// A model's GPU state. Everything a run keeps is in its `GpuRun`; the session
    /// holds one for callers that execute through it directly.
    pub const GpuSession = struct {
        gb: *Self,
        own: GpuRun,

        fn createRun(ctx: *anyopaque) tensor_store_mod.StoreError!backend_mod.Run {
            const s: *GpuSession = @ptrCast(@alignCast(ctx));
            const r = s.gb.allocator.create(GpuRun) catch return error.OutOfMemory;
            r.* = .init(s.gb);
            return r.run();
        }

        /// The session's own run. Its `deinit` is the session's to call, through
        /// `deinitSession`.
        fn ownRun(ctx: *anyopaque) backend_mod.Run {
            const s: *GpuSession = @ptrCast(@alignCast(ctx));
            return s.own.run();
        }

        fn deinitSession(ctx: *anyopaque) void {
            const s: *GpuSession = @ptrCast(@alignCast(ctx));
            s.own.deinitState();
            s.gb.allocator.destroy(s);
        }

        const session_vtable = Session.VTable{
            .createRun = createRun,
            .ownRun = ownRun,
            .deinit = deinitSession,
        };
    };

    // ---- vtable ----

    /// Per-`executeProgram` execution state. Most steps just record into the
    /// current frame; control flow (If/Loop) needs host-visible predicates, which
    /// the compiler has already placed on the CPU — a `Transfer` step pays the one
    /// device poll, and only when the device actually produced the value.
    /// `Frame.records` lets a fixed-trip Loop record its whole unrolled body into
    /// one frame and submit once, with zero syncs.
    const Runner = struct {
        gb: *Self,
        op_ctx: context.Ctx,
        prog: *const ExecutableProgram,
        frame: Frame,

        // Top-level operation scopes avoid double-counting nested If/Loop bodies.
        depth: u32 = 0,
        profiler: ?*profile_mod.Session = null,
        cpu_track: ?profile_mod.TrackId = null,

        /// Submit the pending frame WITHOUT waiting, then keep recording into a
        /// fresh encoder on the same frame (see `Frame.flushInPlace`). No-op when
        /// nothing is recorded. We deliberately do not poll here: queue
        /// submissions execute in order, so a later D2H readback (whose own poll
        /// waits for all prior work) or a later frame sees these results without a
        /// redundant stall. Callers that need the result on the host follow this
        /// with `readI32Scalar`, whose `copyD2H` performs the single poll.
        fn submitPending(r: *Runner) ExecuteProgramError!void {
            r.frame.flushInPlace() catch return error.ExecutionFailed;
        }

        /// Host-read an i32 control value (element 0). `id` is always
        /// CPU-placed — the compiler transferred it if the device wrote it — so
        /// this is a plain read with no submit and no device poll.
        fn readI32Scalar(r: *Runner, id: TensorId) ExecuteProgramError!i32 {
            const lease = try r.op_ctx.control.readI32(id);
            defer lease.release();
            if (lease.vals.len == 0) return error.ExecutionFailed;
            return lease.vals[0];
        }

        /// Device-side equivalent of the CPU's `copyTensorLists`: same-shape
        /// tensors, chunk-for-chunk buffer copies (stays in-frame, no sync).
        fn copyLists(r: *Runner, dst: []const TensorId, src: []const TensorId) ExecuteProgramError!void {
            const hs = r.op_ctx.store;
            for (dst, src) |dst_id, src_id| {
                if (dst_id == src_id) continue;
                const dst_meta = hs.meta(dst_id) catch return error.ExecutionFailed;
                const src_meta = hs.meta(src_id) catch return error.ExecutionFailed;
                if (dst_meta.dtype != src_meta.dtype or dst_meta.rank != src_meta.rank) return error.ExecutionFailed;
                for (dst_meta.shape, src_meta.shape) |a, b| if (a != b) return error.ExecutionFailed;

                const total = dst_meta.chunks;
                if (src_meta.chunks != total) return error.ExecutionFailed;
                var ti: usize = 0;
                while (ti < total) : (ti += 1) {
                    const st = r.op_ctx.store.acquireChunkConst(src_id, ti) catch return error.ExecutionFailed;
                    const dt = r.op_ctx.store.acquireChunkMut(dst_id, ti) catch return error.ExecutionFailed;
                    defer {
                        hs.releaseConst(st.token);
                        hs.releaseMut(dt.token);
                    }
                    if (st.len != dt.len or st.len % 4 != 0) return error.Unsupported;
                    r.frame.recordCopy(
                        r.op_ctx.devmem.bufferFor(st.handle).?,
                        0,
                        r.op_ctx.devmem.bufferFor(dt.handle).?,
                        0,
                        st.len,
                    );
                }
            }
        }

        fn runBlock(r: *Runner, block_id: executable.BlockId) ExecuteProgramError!void {
            const idx: usize = @intCast(block_id);
            if (idx >= r.prog.blocks.len) return error.ExecutionFailed;
            r.depth += 1;
            defer r.depth -= 1;
            for (r.prog.blocks[idx].steps) |step| try r.runStep(step);
        }

        fn runStep(r: *Runner, placed: executable.PlacedStep) ExecuteProgramError!void {
            const step = placed.op;
            const previous_op = r.frame.profile_op;
            r.frame.profile_op = @tagName(std.meta.activeTag(step));
            defer r.frame.profile_op = previous_op;
            const generic_profile = r.profiler != null and r.depth == 0;
            const t0: u64 = if (generic_profile) profile_mod.nowNs() else 0;
            const on_host = placed.placement.kind == .cpu and step != .Transfer;
            (if (on_host) r.runHostStep(step) else r.dispatchStep(step)) catch |e| {
                diagnostic.current().recordStep("gpu", placed, e);
                if (env_util.flagEnabled("AION_GPU_TRACE")) {
                    std.debug.print("[gpu] step {s} failed: {s}\n", .{ @tagName(std.meta.activeTag(step)), @errorName(e) });
                    switch (step) {
                        .ReduceAxis => |s| {
                            const input = r.op_ctx.store.meta(s.a) catch null;
                            const output = r.op_ctx.store.meta(s.out) catch null;
                            if (input) |m| std.debug.print(
                                "[gpu]   input id={} dtype={s} shape={any}\n",
                                .{ s.a, @tagName(m.dtype), m.shape },
                            );
                            if (output) |m| std.debug.print(
                                "[gpu]   output id={} dtype={s} shape={any} axis={} op={s}\n",
                                .{ s.out, @tagName(m.dtype), m.shape, s.axis, @tagName(s.op) },
                            );
                        },
                        .LayerNorm => |s| {
                            const x = r.op_ctx.store.meta(s.x) catch null;
                            const gamma = r.op_ctx.store.meta(s.gamma) catch null;
                            const beta = r.op_ctx.store.meta(s.beta) catch null;
                            const output = r.op_ctx.store.meta(s.out) catch null;
                            if (x) |m| std.debug.print(
                                "[gpu]   x id={} dtype={s} shape={any}\n",
                                .{ s.x, @tagName(m.dtype), m.shape },
                            );
                            if (gamma) |m| std.debug.print("[gpu]   gamma id={} dtype={s} shape={any}\n", .{ s.gamma, @tagName(m.dtype), m.shape });
                            if (beta) |m| std.debug.print("[gpu]   beta id={} dtype={s} shape={any}\n", .{ s.beta, @tagName(m.dtype), m.shape });
                            if (output) |m| std.debug.print(
                                "[gpu]   output id={} dtype={s} shape={any}\n",
                                .{ s.out, @tagName(m.dtype), m.shape },
                            );
                        },
                        else => {},
                    }
                }
                return e;
            };
            if (generic_profile) {
                if (r.cpu_track) |track| r.profiler.?.recordSpan(track, .operation, @tagName(step), t0, profile_mod.nowNs());
            }
        }

        /// A lookup the compiler placed on the host (`placement.hostLookups`): its
        /// table and indices live there, so the CPU kernel reads them in place and
        /// the `Transfer` that follows carries the rows over. It touches no device
        /// state, so it is not an ordering point.
        fn runHostStep(r: *Runner, step: executable.Step) ExecuteProgramError!void {
            const host = r.op_ctx.control.host;
            switch (step) {
                .GatherRows => |s| try host_gather.execGatherRows(null, 1, s, host),
                .Gather => |s| try host_gather.execGather(s, host),
                .GatherND => |s| try host_gather.execGatherND(s, host),
                else => return error.Unsupported,
            }
        }

        fn runTransfer(r: *Runner, transfer: executable.StepTransfer) ExecuteProgramError!void {
            // A transfer is an ordering point. Source and destination each have
            // one physical placement; lowering chooses the concrete copy.
            try r.frame.flushInPlace();
            const hs = r.op_ctx.control.host;
            const src_meta = hs.meta(transfer.src) catch return error.ExecutionFailed;
            const dst_meta = hs.meta(transfer.dst) catch return error.ExecutionFailed;
            if (src_meta.dtype != dst_meta.dtype) return error.ExecutionFailed;
            // The host side is one buffer; the device side may be chunked along
            // dim 0, so each chunk moves its own byte range of the host buffer.
            const to_host = transfer.source.kind == .webgpu and transfer.destination.kind == .cpu;
            const to_device = transfer.source.kind == .cpu and transfer.destination.kind == .webgpu;
            if (!to_host and !to_device) return error.Unsupported;
            const dev_id = if (to_host) transfer.src else transfer.dst;
            const host_id = if (to_host) transfer.dst else transfer.src;
            const chunks = (if (to_host) src_meta else dst_meta).chunks;
            const device = r.op_ctx.devmem.device();
            var at: usize = 0;
            if (to_host) {
                const host = hs.acquireMut(host_id) catch return error.ExecutionFailed;
                defer hs.releaseMut(host.token);
                for (0..chunks) |ci| {
                    const chunk = r.op_ctx.store.acquireChunkConst(dev_id, ci) catch return error.ExecutionFailed;
                    defer r.op_ctx.store.releaseConst(chunk.token);
                    if (at + chunk.len > host.bytes.len) return error.ExecutionFailed;
                    device.copyD2H(host.bytes[at..][0..chunk.len], chunk.handle, chunk.offset) catch return error.ExecutionFailed;
                    at += chunk.len;
                }
                if (at != host.bytes.len) return error.ExecutionFailed;
            } else {
                const host = hs.acquireConst(host_id) catch return error.ExecutionFailed;
                defer hs.releaseConst(host.token);
                for (0..chunks) |ci| {
                    const chunk = r.op_ctx.store.acquireChunkMut(dev_id, ci) catch return error.ExecutionFailed;
                    defer r.op_ctx.store.releaseMut(chunk.token);
                    if (at + chunk.len > host.bytes.len) return error.ExecutionFailed;
                    device.copyH2D(chunk.handle, chunk.offset, host.bytes[at..][0..chunk.len]) catch return error.ExecutionFailed;
                    at += chunk.len;
                }
                if (at != host.bytes.len) return error.ExecutionFailed;
            }
        }

        fn dispatchStep(r: *Runner, step: executable.Step) ExecuteProgramError!void {
            const op_ctx = r.op_ctx;
            const frame = &r.frame;
            switch (step) {
                .ElemwiseBinary => |s| try simple_ops.execElemwiseBinary(op_ctx, frame, s),
                .Unary => |s| try simple_ops.execUnary(op_ctx, frame, s),
                .Copy => |s| try simple_ops.execCopy(op_ctx, frame, s),
                .Cast => |s| try simple_ops.execCast(op_ctx, frame, s),
                .MatMul => |s| try r.gb.matmul.exec(op_ctx, frame, s),
                .MatMulNT => |s| try r.gb.nt.exec(op_ctx, frame, s, &r.gb.matmul),
                .Softmax => |s| try rowwise.execSoftmax(op_ctx, frame, s),
                // The residual is a configuration of the norm, so the kernel choice is
                // made here rather than by a step tag: `add_norm.wgsl` when one is
                // present, the plain rowwise path otherwise.
                .RMSNorm => |s| if (s.residual != null)
                    try rowwise.execAddNorm(op_ctx, frame, s)
                else
                    try rowwise.execNorm(op_ctx, frame, .rmsnorm, s),
                .LayerNorm => |s| try rowwise.execNorm(op_ctx, frame, .layernorm, s),
                .ReduceAll => |s| try rowwise.execReduceAll(op_ctx, frame, s),
                .ReduceAxis => |s| try rowwise.execReduceAxis(op_ctx, frame, s),
                .GatherRows => |s| try decode_ops.execGatherRows(op_ctx, frame, s),
                .GatherND => |s| try decode_ops.execGatherND(op_ctx, frame, s),
                .Gather => |s| try decode_ops.execGather(op_ctx, frame, s),
                .RoPE1D => |s| try decode_ops.execRoPE(op_ctx, frame, s),
                .SequenceAppend => |s| try decode_ops.execSequenceAppend(op_ctx, frame, s),
                .Attention => |s| try attention_exec.execAttention(op_ctx, frame, s),
                .RelPosMHA => |s| try attention_exec.execRelPosMHA(op_ctx, frame, s),
                .Conv1D => |s| try conv_exec.execConv1D(op_ctx, frame, s, &r.gb.matmul),
                .Conv2D => |s| try conv_exec.execConv2D(op_ctx, frame, s, &r.gb.matmul),
                .MaxPool2D => |s| try @import("exec/pool.zig").exec(op_ctx, frame, s),
                .LSTMCellFused => |s| try lstm_exec.execLSTMCell(op_ctx, frame, s, &r.gb.matmul),
                .RFFT => |s| try fft_ops.execRFFT(op_ctx, frame, s),
                .STFT => |s| try fft_ops.execSTFT(op_ctx, frame, s),
                .ArgMax => |s| try rowwise.execArgMax(op_ctx, frame, s),
                .TopK => |s| try rowwise.execTopK(op_ctx, frame, s),
                .ScatterRow => |s| try decode_ops.execScatterRow(op_ctx, frame, s),
                .ConcatScalar => |s| try view_ops.execConcat(op_ctx, frame, s),
                .ReshapeScalar => |s| try view_ops.execPackedCopy(op_ctx, frame, s.dst, s.src),
                .Transpose2DScalar => |s| try view_ops.execTranspose2D(op_ctx, frame, s),
                .SliceNDScalar => |s| try view_ops.execSliceND(op_ctx, frame, s),
                .Transfer => |s| try r.runTransfer(s),

                .If => |s| {
                    const take_then = (try r.readI32Scalar(s.cond)) != 0;
                    const count: usize = @intCast(s.output_count);
                    if (count > executable.MAX_CONTROL_OUTPUTS) return error.ExecutionFailed;
                    if (take_then) {
                        try r.runBlock(s.then_block);
                        try r.copyLists(s.outputs[0..count], s.then_outputs[0..count]);
                    } else {
                        try r.runBlock(s.else_block);
                        try r.copyLists(s.outputs[0..count], s.else_outputs[0..count]);
                    }
                },

                .Loop => |s| {
                    const carried_count: usize = @intCast(s.carried_count);
                    if (carried_count > executable.MAX_LOOP_CARRIED) return error.ExecutionFailed;
                    var requested: usize = s.static_max_trip_count;
                    if (s.trip_count) |tid| {
                        const raw = try r.readI32Scalar(tid);
                        if (raw < 0) return error.ExecutionFailed;
                        requested = @intCast(raw);
                    }
                    const max_iters = @min(requested, s.static_max_trip_count);

                    var iter: usize = 0;
                    while (iter < max_iters) : (iter += 1) {
                        if (s.check_before) {
                            if (s.cond) |cid| {
                                const p = try r.readI32Scalar(cid);
                                if (p == 0) break;
                            }
                        }
                        try r.runBlock(s.body_block);
                        // A logical tensor keeps its backing and placement across
                        // the handoff. Swapping complete storage records here made
                        // caller-bound state change ownership after execution.
                        try r.copyLists(s.carried[0..carried_count], s.body_carried_outputs[0..carried_count]);
                        if (!s.check_before) {
                            if (s.cond) |cid| {
                                const p = try r.readI32Scalar(cid);
                                if (p == 0) break;
                            }
                        }
                    }
                },
            }
        }
    };

    fn runProgram(self: *Self, session: *GpuRun, prog: *const ExecutableProgram) ExecuteProgramError!void {
        // A program carries the placement it was compiled for, and its host reads
        // were made explicit against that placement. Executing one compiled for
        // somewhere else would silently reintroduce undeclared host reads, so
        // refuse rather than run it.
        if (prog.target.kind != .webgpu) {
            if (env_util.flagEnabled("AION_GPU_TRACE"))
                std.debug.print("[gpu] placement guard rejected target {s}\n", .{@tagName(prog.target.kind)});
            return error.Unsupported;
        }

        const invocation = self.profile_invocations.fetchAdd(1, .monotonic);
        const profile_config = self.profile_config;
        const generic_profile = profile_config.captures(invocation);
        var profile_session: ?profile_mod.Session = if (generic_profile) profile_mod.Session.init(self.allocator, profile_config, "WebGPU program") else null;
        defer if (profile_session) |*p| p.deinit();
        const cpu_track = if (profile_session) |*p| p.addTrack("CPU", .host) else null;
        const gpu_track = if (profile_session) |*p| p.addTrack("GPU", .device) else null;

        var timestamp_profiler: ?TimestampProfiler = null;
        if (generic_profile and gpu_track != null) {
            if (self.gpu.timestamp_query) {
                const query_capacity: u32 = @intCast(@min(@as(usize, 4096), profile_config.event_capacity *| 2));
                const profile_gpu = env_util.getOwned(std.heap.page_allocator, "AION_PROFILE_GPU");
                defer if (profile_gpu) |raw| std.heap.page_allocator.free(raw);
                const timestamp_mode: timestamp_profile.Mode = if (profile_gpu) |raw|
                    if (std.mem.eql(u8, raw, "pass")) .pass else .dispatch
                else
                    .dispatch;
                timestamp_profiler = TimestampProfiler.init(self.allocator, self.gpu, query_capacity, &profile_session.?, gpu_track.?, timestamp_mode) catch null;
            } else {
                std.debug.print("[aion-profile] GPU track unavailable: adapter does not support timestamp-query\n", .{});
            }
        }
        defer if (timestamp_profiler) |*p| p.deinit();

        var runner: Runner = .{
            .gb = self,
            .op_ctx = .{
                .gpu = self.gpu,
                .devmem = &self.devmem,
                .pipes = &self.pipes,
                .allocator = self.allocator,
                .store = session.deviceStore(),
                .control = .{ .host = session.host },
                .scratch = &session.scratch,
                .dq_scratch = &session.dq_scratch,
                .nt_scratch = &session.nt_scratch,
                .tune = &self.tune,
            },
            .prog = prog,
            .frame = try Frame.init(self.allocator, self.gpu),
        };
        defer runner.frame.deinit();
        runner.profiler = if (profile_session) |*p| p else null;
        runner.cpu_track = cpu_track;
        if (timestamp_profiler) |*p| runner.frame.timestamps = p;

        // Reuse this run's pooled per-dispatch uniforms and cached bind groups.
        // Its previous program's work was submitted before this one's uniform
        // writes, and the queue runs it first, so rewriting them is safe.
        session.uniform_pool.reset();
        session.bind_cache.reset();
        runner.frame.uniform_pool = &session.uniform_pool;
        runner.frame.bind_cache = &session.bind_cache;

        const t_start: u64 = if (generic_profile) profile_mod.nowNs() else 0;

        // Chunked submit (see `submit_chunk`): queue ordering and wgpu's
        // cross-submit resource tracking preserve correctness. For a program with
        // control flow the inner submitPending calls already split frames; this
        // just adds periodic flushes.
        var since_submit: usize = 0;
        for (prog.steps) |placed| {
            try runner.runStep(placed);
            since_submit += 1;
            if (since_submit >= self.submit_chunk) {
                const t_chunk_submit: u64 = if (generic_profile) profile_mod.nowNs() else 0;
                runner.submitPending() catch |e| {
                    if (env_util.flagEnabled("AION_GPU_TRACE"))
                        std.debug.print("[gpu] chunk submit failed: {s}\n", .{@errorName(e)});
                    return e;
                };
                if (generic_profile) {
                    if (cpu_track) |track| profile_session.?.recordSpan(track, .phase, "chunk submit", t_chunk_submit, profile_mod.nowNs());
                }
                since_submit = 0;
            }
        }

        const t_recorded: u64 = if (generic_profile) profile_mod.nowNs() else 0;

        runner.frame.submit();
        const t_final_submitted: u64 = if (generic_profile) profile_mod.nowNs() else 0;

        const t_outputs_finished: u64 = if (generic_profile) profile_mod.nowNs() else 0;

        if (timestamp_profiler) |*p| {
            p.readResults() catch |e| std.debug.print("[aion-profile] GPU timestamp read failed: {s}\n", .{@errorName(e)});
        }

        const t_profile_finished = if (generic_profile) profile_mod.nowNs() else 0;
        if (profile_session) |*p| {
            if (cpu_track) |track| {
                p.recordSpan(track, .phase, "record", t_start, t_recorded);
                p.recordSpan(track, .phase, "final submit", t_recorded, t_final_submitted);
                p.recordSpan(track, .wait, "output readback", t_final_submitted, t_outputs_finished);
                p.recordSpan(track, .phase, "profiler readback", t_outputs_finished, t_profile_finished);
                p.recordSpan(track, .phase, "program", t_start, t_outputs_finished);
            }
            p.report();
        }
    }

    fn kindImpl(_: *anyopaque) BackendKind {
        return .webgpu;
    }

    fn nameImpl(_: *anyopaque) []const u8 {
        return "Aion WebGPU Backend";
    }

    fn capsImpl(_: *anyopaque) BackendCaps {
        return .{}; // f32 compute only; refine as kernels land.
    }

    fn deinitImpl(_: *anyopaque) void {
        // No-op: the GpuBackend is owned by its creator (call GpuBackend.deinit
        // directly). Context's external-backend arm never calls this.
    }

    const vtable = Backend.VTable{
        .kind = kindImpl,
        .name = nameImpl,
        .caps = capsImpl,
        .deinit = deinitImpl,
        .createSession = createSessionImpl,
    };
};

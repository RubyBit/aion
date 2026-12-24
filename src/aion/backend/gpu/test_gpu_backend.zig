// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
//! GPU backend end-to-end correctness test. Compiles a small graph
//! (`silu(a + b)`), runs it on both the CPU backend and the WebGPU `GpuBackend`,
//! and asserts the outputs match — proving the kernels + residency + dispatch
//! are correct end-to-end on real hardware.
//!
//! Part of the GPU test artifact (`src/tests_gpu.zig`; it links wgpu-native),
//! wired into `zig build test` when `-Dgpu` is on. When no GPU adapter is
//! available (headless CI), the test skips itself rather than failing.
//!
//! Tests request the HIGH-POWER adapter so a discrete GPU (the primary deploy
//! target) is what gets validated — the default adapter is often an iGPU, and
//! at least one real driver-level miscompile (signed `%` on negative i32,
//! NVIDIA Vulkan) only reproduced on the discrete card.

const std = @import("std");

const aion = @import("aion");

const gpu = aion.gpu; // feature-gated GPU backend (root.zig exposes it when -Dgpu)

/// These tests execute on the GPU, so their programs must be compiled for it:
/// placement decides where each step runs and which reads cross back to the host.
/// The CPU reference run replays the same program — a transfer is just a copy there.
const wgpu = gpu.wgpu; // the wgpu helper, re-exported by the backend

/// The device a test runs on (wgpu-native is linked into the test, see
/// `addGpuTest` in build.zig). No adapter (headless CI) skips the test.
fn testGpu() !wgpu.Gpu {
    try wgpu.useLinked();
    return wgpu.Gpu.init(.{ .power = .high }) catch error.SkipZigTest;
}

// Not a check: puts the GPU each run used, and the limits aion reads, in the log,
// so a failure on a machine we can't touch (a CI runner) says what it ran on.
test "gpu device report" {
    try wgpu.useLinked();
    var descs: [wgpu.max_adapters]wgpu.AdapterDesc = undefined;
    const n = try wgpu.enumerateAdapters(&descs);
    for (descs[0..@min(n, descs.len)], 0..) |d, i| {
        std.debug.print("[gpu] adapter {d}: {s} ({s}, {s}) vendor=0x{x} supported={}\n", .{ i, d.nameSlice(), d.backendName(), d.kindName(), d.vendor_id, d.supported });
    }
    var device = try testGpu();
    defer device.deinit();
    const desc = device.describe();
    std.debug.print("[gpu] tests run on: {s} ({s}) limits={any}\n", .{ desc.nameSlice(), desc.backendName(), device.limits });
}

test "gpu adapters: entry i is the device adapter_index i opens" {
    try wgpu.useLinked();
    var descs: [wgpu.max_adapters]wgpu.AdapterDesc = undefined;
    const n = try wgpu.enumerateAdapters(&descs);
    var opened: usize = 0;
    for (descs[0..n], 0..) |want, i| {
        if (!want.supported) continue;
        var device = try wgpu.Gpu.init(.{ .adapter_index = i });
        defer device.deinit();
        const got = device.describe();
        try std.testing.expectEqualStrings(want.nameSlice(), got.nameSlice());
        try std.testing.expectEqual(want.backend, got.backend);
        opened += 1;
    }
    // None aion can run on (headless CI, or only software adapters without
    // shader-f16, like the Windows runners' WARP): nothing was checked.
    if (opened == 0) return error.SkipZigTest;
}

const matmul_q8_mx = gpu.matmul_q8_mx;
const matmul_q8_mx16 = gpu.matmul_q8_mx16;

const StorageManager = aion.storage_manager.StorageManager;
const Graph = aion.graph.Graph;
const TensorId = aion.storage_manager.TensorId;

const M = 16;
const N = 64;
const COUNT = M * N;

/// Build `silu(a + b)` over two [M,N] f32 inputs; returns the compiled program
/// + the output tensor id.
fn buildProgram(alloc: std.mem.Allocator, mgr: *StorageManager) !struct { prog: aion.program.Program, out: TensorId } {
    const shape = [_]usize{ M, N };
    const a_id = try mgr.createTensor(.f32, &shape, .{});
    const b_id = try mgr.createTensor(.f32, &shape, .{});

    var a_data: [COUNT]f32 = undefined;
    var b_data: [COUNT]f32 = undefined;
    for (0..COUNT) |i| {
        a_data[i] = @as(f32, @floatFromInt(i)) * 0.01 - 2.0;
        b_data[i] = @as(f32, @floatFromInt(i)) * -0.005 + 0.5;
    }
    try mgr.writeFromPackedScalar(a_id, std.mem.sliceAsBytes(a_data[0..]));
    try mgr.writeFromPackedScalar(b_id, std.mem.sliceAsBytes(b_data[0..]));

    var g = Graph.init(alloc);
    defer g.deinit();
    const av = try g.addInput(.f32, &shape);
    try g.bindExternal(av, a_id);
    const bv = try g.addInput(.f32, &shape);
    try g.bindExternal(bv, b_id);
    const sum = try g.addElemwiseBinary(.add, av, bv);
    const res = try g.addUnary(.silu, sum);
    try g.setOutputs(&[_]aion.graph.ValueId{res});

    const prog = try aion.program.compileGraph(alloc, &g, mgr, .init(.{ .kind = .gpu }, .row_major));
    return .{ .prog = prog, .out = prog.outputs[0] };
}

fn readOutput(mgr: *StorageManager, id: TensorId, dst: []f32) !void {
    try mgr.readToPackedScalar(id, std.mem.sliceAsBytes(dst));
}

/// Materialize the compiler's placement decision. The GPU backend deliberately
/// has no host-staging fallback: callers must hand it device-backed operands.
fn placeProgramOnGpu(mgr: *StorageManager, prog: *const aion.program.Program, gb: *gpu.GpuBackend) !void {
    try aion.program.materializePlacements(mgr, prog, .{ .kind = .gpu, .index = 0 }, gb.devmem.device());
}

/// Read a result without changing its placement. This is an explicit D2H copy
/// into a temporary CPU tensor, not an executor-side implicit synchronization.
fn readPlacedOutput(mgr: *StorageManager, id: TensorId, dst: []u8) !void {
    if ((try mgr.tensorDevice(id)).kind == .cpu) return mgr.readToPackedScalar(id, dst);

    const source = try mgr.getConst(id);
    var shape: [8]usize = undefined;
    const rank: usize = @intCast(source.rank);
    @memcpy(shape[0..rank], source.shape);
    const mirror = try mgr.createTensor(source.dtype, shape[0..rank], .{
        .quant_axis = source.quant_axis,
    });
    defer mgr.releaseTensorData(mirror) catch {};
    try mgr.copyTensorData(mirror, id);
    try mgr.readToPackedScalar(mirror, dst);
}

test "gpu backend: silu(a+b) matches CPU reference" {
    const alloc = std.testing.allocator;

    // No adapter available (e.g. headless CI) → skip rather than fail.
    var device = try testGpu();
    defer device.deinit();

    var gb = gpu.GpuBackend.init(alloc, &device);
    defer gb.deinit();

    // --- CPU reference ---
    var cpu_result: [COUNT]f32 = undefined;
    {
        var mgr = StorageManager.init(alloc);
        defer mgr.deinit();
        var built = try buildProgram(alloc, &mgr);
        defer built.prog.deinit();
        var cpu = aion.cpu.CpuBackend.init(alloc);
        defer cpu.deinit();
        try aion.program.materializeOnHost(&mgr, &built.prog);
        try cpu.backend().executeProgram(&built.prog, mgr.tensorStore());
        try readOutput(&mgr, built.out, cpu_result[0..]);
    }

    // --- GPU ---
    var gpu_result: [COUNT]f32 = undefined;
    {
        var mgr = StorageManager.init(alloc);
        defer mgr.deinit();
        var built = try buildProgram(alloc, &mgr);
        defer built.prog.deinit();
        try placeProgramOnGpu(&mgr, &built.prog, &gb);
        try gb.backend().executeProgram(&built.prog, mgr.tensorStore());
        try readPlacedOutput(&mgr, built.out, std.mem.sliceAsBytes(gpu_result[0..]));
    }

    // --- compare ---
    for (0..COUNT) |i| {
        try std.testing.expectApproxEqAbs(cpu_result[i], gpu_result[i], 1e-4);
    }
}

// A matmul with no dimension a multiple of the kernel's blocks.
const MM_M = 96;
const MM_K = 160;
const MM_N = 128;

/// Build `C = A @ B` over [MM_M,MM_K] @ [MM_K,MM_N] f32. Returns the compiled
/// program + the output tensor id.
fn buildMatMulProgram(alloc: std.mem.Allocator, mgr: *StorageManager) !struct { prog: aion.program.Program, out: TensorId } {
    const a_id = try mgr.createTensor(.f32, &[_]usize{ MM_M, MM_K }, .{});
    const b_id = try mgr.createTensor(.f32, &[_]usize{ MM_K, MM_N }, .{});

    const a_data = try alloc.alloc(f32, MM_M * MM_K);
    defer alloc.free(a_data);
    const b_data = try alloc.alloc(f32, MM_K * MM_N);
    defer alloc.free(b_data);
    for (a_data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.1;
    for (b_data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.2;
    try mgr.writeFromPackedScalar(a_id, std.mem.sliceAsBytes(a_data));
    try mgr.writeFromPackedScalar(b_id, std.mem.sliceAsBytes(b_data));

    var g = Graph.init(alloc);
    defer g.deinit();
    const av = try g.addInput(.f32, &[_]usize{ MM_M, MM_K });
    try g.bindExternal(av, a_id);
    const bv = try g.addInput(.f32, &[_]usize{ MM_K, MM_N });
    try g.bindExternal(bv, b_id);
    const cv = try g.addMatMul(av, bv, 1.0, 0.0);
    try g.setOutputs(&[_]aion.graph.ValueId{cv});

    const prog = try aion.program.compileGraph(alloc, &g, mgr, .init(.{ .kind = .gpu }, .row_major));
    return .{ .prog = prog, .out = prog.outputs[0] };
}

test "gpu backend: matmul matches CPU reference" {
    const alloc = std.testing.allocator;

    var device = try testGpu();
    defer device.deinit();

    var gb = gpu.GpuBackend.init(alloc, &device);
    defer gb.deinit();

    const cpu_result = try alloc.alloc(f32, MM_M * MM_N);
    defer alloc.free(cpu_result);
    const gpu_result = try alloc.alloc(f32, MM_M * MM_N);
    defer alloc.free(gpu_result);

    {
        var mgr = StorageManager.init(alloc);
        defer mgr.deinit();
        var built = try buildMatMulProgram(alloc, &mgr);
        defer built.prog.deinit();
        var cpu = aion.cpu.CpuBackend.init(alloc);
        defer cpu.deinit();
        try aion.program.materializeOnHost(&mgr, &built.prog);
        try cpu.backend().executeProgram(&built.prog, mgr.tensorStore());
        try readOutput(&mgr, built.out, cpu_result);
    }

    {
        var mgr = StorageManager.init(alloc);
        defer mgr.deinit();
        var built = try buildMatMulProgram(alloc, &mgr);
        defer built.prog.deinit();
        try placeProgramOnGpu(&mgr, &built.prog, &gb);
        try gb.backend().executeProgram(&built.prog, mgr.tensorStore());
        try readPlacedOutput(&mgr, built.out, std.mem.sliceAsBytes(gpu_result));
    }

    for (cpu_result, gpu_result) |cv, gv| {
        try std.testing.expectApproxEqAbs(cv, gv, 1e-3);
    }
}

// Small GEMMs expose adjacent invocations overwriting components of a shared
// A vec4 on Metal. Check each staging path explicitly, rather than letting the
// autotuner choose which shader receives regression coverage.
fn checkMatmulSharedRows(entry: []const u8, m: usize, k: usize, n: usize) !void {
    const alloc = std.testing.allocator;
    var device = try testGpu();
    defer device.deinit();
    if (std.mem.endsWith(u8, entry, "_mx") and !device.limits.matrix_f32) return error.SkipZigTest;
    var gb = gpu.GpuBackend.init(alloc, &device);
    defer gb.deinit();
    for (gb.matmul.generated, 0..) |generated, i| {
        if (std.mem.eql(u8, generated.entry, entry)) {
            // The arena still owns all generated shaders. Restrict only this
            // test backend's menu, without changing process environment state.
            gb.matmul.generated = gb.matmul.generated[i .. i + 1];
            break;
        }
    }
    try std.testing.expectEqual(@as(usize, 1), gb.matmul.generated.len);

    var mgr = StorageManager.init(alloc);
    defer mgr.deinit();
    const a_shape = [_]usize{ m, k };
    const b_shape = [_]usize{ k, n };
    const a_id = try mgr.createTensor(.f32, &a_shape, .{});
    const b_id = try mgr.createTensor(.f32, &b_shape, .{});
    const a_data = try alloc.alloc(f32, m * k);
    defer alloc.free(a_data);
    const b_data = try alloc.alloc(f32, k * n);
    defer alloc.free(b_data);
    const actual = try alloc.alloc(f32, m * n);
    defer alloc.free(actual);
    for (a_data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 7 + 3) % 29)) - 14)) * 0.125;
    for (b_data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 11 + 5) % 31)) - 15)) * 0.125;
    try mgr.writeFromPackedScalar(a_id, std.mem.sliceAsBytes(a_data));
    try mgr.writeFromPackedScalar(b_id, std.mem.sliceAsBytes(b_data));

    var g = Graph.init(alloc);
    defer g.deinit();
    const av = try g.addInput(.f32, &a_shape);
    try g.bindExternal(av, a_id);
    const bv = try g.addInput(.f32, &b_shape);
    try g.bindExternal(bv, b_id);
    const y = try g.addMatMul(av, bv, 1.0, 0.0);
    try g.setOutputs(&.{y});
    var prog = try aion.program.compileGraph(alloc, &g, &mgr, .init(.{ .kind = .gpu }, .row_major));
    defer prog.deinit();
    try placeProgramOnGpu(&mgr, &prog, &gb);
    for (0..3) |_| {
        try gb.backend().executeProgram(&prog, mgr.tensorStore());
        try std.testing.expectEqualStrings(entry, gb.matmul.lastChoiceEntry().?);
        try readPlacedOutput(&mgr, prog.outputs[0], std.mem.sliceAsBytes(actual));
        for (0..m) |row| {
            for (0..n) |col| {
                var expected: f32 = 0;
                for (0..k) |inner| expected += a_data[row * k + inner] * b_data[inner * n + col];
                try std.testing.expectApproxEqAbs(expected, actual[row * n + col], 1e-5);
            }
        }
    }
}

/// Run `[m, k] @ [k, n]` on `gb` and check it against a direct sum.
fn checkMatmulOn(gb: *gpu.GpuBackend, m: usize, k: usize, n: usize) !void {
    const alloc = std.testing.allocator;
    var mgr = StorageManager.init(alloc);
    defer mgr.deinit();
    const a_shape = [_]usize{ m, k };
    const b_shape = [_]usize{ k, n };
    const a_id = try mgr.createTensor(.f32, &a_shape, .{});
    const b_id = try mgr.createTensor(.f32, &b_shape, .{});
    const a_data = try alloc.alloc(f32, m * k);
    defer alloc.free(a_data);
    const b_data = try alloc.alloc(f32, k * n);
    defer alloc.free(b_data);
    const actual = try alloc.alloc(f32, m * n);
    defer alloc.free(actual);
    for (a_data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 7 + 3) % 29)) - 14)) * 0.125;
    for (b_data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 11 + 5) % 31)) - 15)) * 0.125;
    try mgr.writeFromPackedScalar(a_id, std.mem.sliceAsBytes(a_data));
    try mgr.writeFromPackedScalar(b_id, std.mem.sliceAsBytes(b_data));

    var g = Graph.init(alloc);
    defer g.deinit();
    const av = try g.addInput(.f32, &a_shape);
    try g.bindExternal(av, a_id);
    const bv = try g.addInput(.f32, &b_shape);
    try g.bindExternal(bv, b_id);
    try g.setOutputs(&.{try g.addMatMul(av, bv, 1.0, 0.0)});
    var prog = try aion.program.compileGraph(alloc, &g, &mgr, .init(.{ .kind = .gpu }, .row_major));
    defer prog.deinit();
    try placeProgramOnGpu(&mgr, &prog, gb);
    try gb.backend().executeProgram(&prog, mgr.tensorStore());
    try readPlacedOutput(&mgr, prog.outputs[0], std.mem.sliceAsBytes(actual));
    for (0..m) |row| {
        for (0..n) |col| {
            var expected: f32 = 0;
            for (0..k) |inner| expected += a_data[row * k + inner] * b_data[inner * n + col];
            try std.testing.expectApproxEqAbs(expected, actual[row * n + col], 1e-4);
        }
    }
}

// A model run at many input lengths is timed once per size class, not once per
// length: rows 137, 151 and 201 share one choice (each still runs, and matches,
// at its own size), and 300 is the next class. N = 96 divides no 128-wide tile,
// so every length here has the same candidates.
test "gpu backend: matmul lengths in one size class share one tuning" {
    const alloc = std.testing.allocator;
    var device = try testGpu();
    defer device.deinit();
    var gb = gpu.GpuBackend.init(alloc, &device);
    defer gb.deinit();

    for ([_]usize{ 137, 151, 201 }) |m| try checkMatmulOn(&gb, m, 64, 96);
    try std.testing.expectEqual(@as(usize, 1), gb.tune.count(.gemm));
    try checkMatmulOn(&gb, 300, 64, 96);
    try std.testing.expectEqual(@as(usize, 2), gb.tune.count(.gemm));
}

// A batch-one f32 matmul (a fully connected layer at batch one) is a matvec: it
// streams B once instead of staging it through a tiled GEMM. N is a multiple of 4
// but of no tile, and K of nothing in particular.
fn buildMatvecF32(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const a = try makeInput(&g, mgr, &.{ 1, 300 }, 90);
    const b = try makeInput(&g, mgr, &.{ 300, 4100 }, 91);
    return finishProg(alloc, &g, mgr, try g.addMatMul(a, b, 1.0, 0.0));
}

test "gpu backend: batch-one f32 matmul (matvec) matches CPU" {
    try expectGpuMatchesCpu(buildMatvecF32, 4100, 1e-4);
}

/// `permute(x, [0, 2, 1, 3]) @ w` for `x` `[1, t, 3, d]`: heads moved ahead of time,
/// which the matmul reads in place through a row and a batch stride. `w` is
/// `[3, d, 5]` per head, or `[d, 5]` shared.
fn buildPermutedA(comptime t: usize, comptime d: usize, comptime per_head: bool) fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg {
    return struct {
        fn build(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
            var g = Graph.init(alloc);
            defer g.deinit();
            const x = try makeInput(&g, mgr, &.{ 1, t, 3, d }, 92);
            const w = try makeInput(&g, mgr, if (per_head) &.{ 3, d, 5 } else &.{ d, 5 }, 93);
            return finishProg(alloc, &g, mgr, try g.addMatMul(try g.addViewPermute(x, &.{ 0, 2, 1, 3 }), w, 0.5, 0.0));
        }
    }.build;
}

// One row and many, rows a multiple of four floats apart and not, one weight per
// head and one shared.
test "gpu backend: matmul over a permuted A read in place matches CPU" {
    try expectGpuMatchesCpu(buildPermutedA(1, 8, true), 3 * 1 * 5, 1e-4);
    try expectGpuMatchesCpu(buildPermutedA(37, 8, true), 3 * 37 * 5, 1e-4);
    try expectGpuMatchesCpu(buildPermutedA(37, 6, true), 3 * 37 * 5, 1e-4);
    try expectGpuMatchesCpu(buildPermutedA(37, 8, false), 3 * 37 * 5, 1e-4);
    try expectGpuMatchesCpu(buildPermutedA(1, 6, false), 3 * 1 * 5, 1e-4);
}

/// `[2, 3, M, K] @ B`, where B has batches for some of C's axes: shared across
/// the leading one (`[3, K, N]`, `[1, 3, K, N]`), one per batch, or one for all.
fn buildBatchShared(comptime b_shape: []const usize) fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg {
    return struct {
        fn build(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
            var g = Graph.init(alloc);
            defer g.deinit();
            const a = try makeInput(&g, mgr, &.{ 2, 3, 7, 6 }, 94);
            const b = try makeInput(&g, mgr, b_shape, 95);
            return finishProg(alloc, &g, mgr, try g.addMatMul(a, b, 1.0, 0.0));
        }
    }.build;
}

test "gpu backend: matmul with a B shared across leading batch axes matches CPU" {
    try expectGpuMatchesCpu(buildBatchShared(&.{ 3, 6, 5 }), 2 * 3 * 7 * 5, 1e-4);
    try expectGpuMatchesCpu(buildBatchShared(&.{ 1, 3, 6, 5 }), 2 * 3 * 7 * 5, 1e-4);
    try expectGpuMatchesCpu(buildBatchShared(&.{ 2, 3, 6, 5 }), 2 * 3 * 7 * 5, 1e-4);
    try expectGpuMatchesCpu(buildBatchShared(&.{ 6, 5 }), 2 * 3 * 7 * 5, 1e-4);
}

test "gpu backend: matmul shared rows scalar staging" {
    try checkMatmulSharedRows("mm_128x128x8_8x8_s", 8, 4, 16);
    try checkMatmulSharedRows("mm_128x128x8_8x8_s", 9, 20, 12);
    try checkMatmulSharedRows("mm_128x128x8_8x8_s", 5, 7, 3);
}

test "gpu backend: matmul shared rows vec4 staging" {
    try checkMatmulSharedRows("mm_128x128x8_8x8_v", 8, 4, 16);
    try checkMatmulSharedRows("mm_128x128x8_8x8_v", 9, 20, 12);
}

test "gpu backend: matmul shared rows double-buffered staging" {
    try checkMatmulSharedRows("mm_128x128x16_8x8_v_db", 8, 4, 16);
    try checkMatmulSharedRows("mm_128x128x16_8x8_v_db", 9, 20, 12);
}

// Matrix tiles read A and B in place, so a block at the far edge of C slides back
// inside it: whole blocks, an edge each way, and the least a block can cover.
test "gpu backend: matmul on matrix tiles" {
    try checkMatmulSharedRows("mm_32x32x8_8x8_s_mx", 64, 16, 96);
    try checkMatmulSharedRows("mm_32x32x8_8x8_s_mx", 45, 24, 70);
    try checkMatmulSharedRows("mm_32x32x8_8x8_s_mx", 32, 8, 32);
    try checkMatmulSharedRows("mm_32x64x8_8x8_s_mx", 33, 16, 100);
    try checkMatmulSharedRows("mm_64x32x8_8x8_s_mx", 100, 16, 50);
    try checkMatmulSharedRows("mm_8x32x8_8x8_s_mx", 9, 8, 40);
}

// ---- shared CPU-vs-GPU runner for the simple/row-wise op tests --------------

const BuiltProg = struct { prog: aion.program.Program, out: TensorId };

/// Build the same program twice (fresh storage each time), run it on the CPU
/// backend and the GPU backend, and compare the packed f32 outputs.
/// Normalized mean squared error, `mse(a, b) / mse(a, 0)`.
///
/// Scale-free, which an absolute tolerance is not: bounding a matmul's disagreement
/// in absolute terms really bounds its operands' magnitudes, so the number has to be
/// re-picked whenever the test data changes.
fn nmse(a: []const f32, b: []const f32) f64 {
    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (a, b) |av, bv| {
        const d: f64 = @as(f64, av) - @as(f64, bv);
        num += d * d;
        den += @as(f64, av) * @as(f64, av);
    }
    return if (den == 0.0) num else num / den;
}

fn runOnBothBackends(
    comptime buildFn: fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg,
    cpu_result: []f32,
    gpu_result: []f32,
) !void {
    return runOnBothBackendsWith(buildFn, cpu_result, gpu_result, .{});
}

const RunOpts = struct {
    /// Lowers the device's per-binding limit, so a tensor past it is placed as
    /// dim-0 chunks.
    binding_limit: ?u64 = null,
    /// Leaves the GPU backend only its matrix-tile kernels, so a product they
    /// cannot take fails instead of running on another kernel. Skips the test on
    /// a device without the units.
    matrix_tiles: bool = false,
    /// Whether the GPU backend may use f16 matrix tiles where the device has them.
    /// Off keeps an exactly-compared test on the f32 kernels other devices run;
    /// `require` skips the test on a device without the tiles.
    f16_tiles: enum { allow, forbid, require } = .allow,
    /// Checks the GPU backend after it ran the program.
    inspect: ?*const fn (*const gpu.GpuBackend) anyerror!void = null,
    /// Steps the GPU backend records between submits, to move where a program
    /// is split.
    submit_chunk: ?usize = null,
    /// The candidate every tuned choice takes where eligible (`Tuner.pinned`).
    tune_pin: ?usize = null,
};

fn runOnBothBackendsWith(
    comptime buildFn: fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg,
    cpu_result: []f32,
    gpu_result: []f32,
    opts: RunOpts,
) !void {
    const alloc = std.testing.allocator;

    var device = try testGpu();
    defer device.deinit();
    if (opts.binding_limit) |limit| device.limits.max_storage_binding_bytes = limit;
    switch (opts.f16_tiles) {
        .allow => {},
        .forbid => device.limits.matrix_f16 = false,
        .require => if (!device.limits.matrix_f16) return error.SkipZigTest,
    }
    var gb = gpu.GpuBackend.init(alloc, &device);
    defer gb.deinit();
    if (opts.submit_chunk) |steps| gb.submit_chunk = steps;
    gb.tune.pinned = opts.tune_pin;
    if (opts.matrix_tiles) {
        if (!device.limits.matrix_f32) return error.SkipZigTest;
        // Each menu ends with its matrix configs.
        inline for (.{ "generated", "generated_rows", "generated_conv" }) |menu| {
            const all = @field(gb.matmul, menu);
            const first = for (all, 0..) |g, i| {
                if (g.cfg.matrix) break i;
            } else all.len;
            @field(gb.matmul, menu) = all[first..];
        }
    }

    {
        var mgr = StorageManager.init(alloc);
        defer mgr.deinit();
        var built = buildFn(alloc, &mgr) catch |e| {
            std.debug.print("build (cpu phase) failed: {s}\n", .{@errorName(e)});
            return e;
        };
        defer built.prog.deinit();
        var cpu = aion.cpu.CpuBackend.init(alloc);
        defer cpu.deinit();
        try aion.program.materializeOnHost(&mgr, &built.prog);
        cpu.backend().executeProgram(&built.prog, mgr.tensorStore()) catch |e| {
            std.debug.print("cpu execute failed: {s}\n", .{@errorName(e)});
            return e;
        };
        try mgr.readToPackedScalar(built.out, std.mem.sliceAsBytes(cpu_result));
    }
    {
        var mgr = StorageManager.init(alloc);
        defer mgr.deinit();
        var built = buildFn(alloc, &mgr) catch |e| {
            std.debug.print("build (gpu phase) failed: {s}\n", .{@errorName(e)});
            return e;
        };
        defer built.prog.deinit();
        try placeProgramOnGpu(&mgr, &built.prog, &gb);
        gb.backend().executeProgram(&built.prog, mgr.tensorStore()) catch |e| {
            std.debug.print("gpu execute failed: {s}\n", .{@errorName(e)});
            return e;
        };
        try readPlacedOutput(&mgr, built.out, std.mem.sliceAsBytes(gpu_result));
    }
    if (opts.inspect) |inspect| try inspect(&gb);
}

fn expectGpuMatchesCpu(comptime buildFn: fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg, out_len: usize, tol: f32) !void {
    return expectGpuMatchesCpuWith(buildFn, out_len, tol, .{});
}

fn expectGpuMatchesCpuWith(
    comptime buildFn: fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg,
    out_len: usize,
    tol: f32,
    opts: RunOpts,
) !void {
    const alloc = std.testing.allocator;
    const cpu_result = try alloc.alloc(f32, out_len);
    defer alloc.free(cpu_result);
    const gpu_result = try alloc.alloc(f32, out_len);
    defer alloc.free(gpu_result);
    try runOnBothBackendsWith(buildFn, cpu_result, gpu_result, opts);

    for (cpu_result, gpu_result, 0..) |cv, gv, i| {
        std.testing.expectApproxEqAbs(cv, gv, tol) catch |e| {
            std.debug.print("mismatch at [{d}]: cpu={d} gpu={d}\n", .{ i, cv, gv });
            return e;
        };
    }
}

/// `expectGpuMatchesCpu` with the device's per-binding limit lowered to
/// `binding_limit`, so the test's weight is placed as dim-0 chunks.
fn expectGpuMatchesCpuChunked(
    comptime buildFn: fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg,
    out_len: usize,
    tol: f32,
    binding_limit: u64,
) !void {
    return expectGpuMatchesCpuWith(buildFn, out_len, tol, .{ .binding_limit = binding_limit });
}

/// For comparisons where the two backends quantize different operands, so what is
/// bounded is a relative error and not a distance.
fn expectGpuMatchesCpuNmse(
    comptime buildFn: fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg,
    out_len: usize,
    max_nmse: f64,
) !void {
    return expectGpuMatchesCpuNmseWith(buildFn, out_len, max_nmse, .{});
}

fn expectGpuMatchesCpuNmseWith(
    comptime buildFn: fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg,
    out_len: usize,
    max_nmse: f64,
    opts: RunOpts,
) !void {
    const alloc = std.testing.allocator;
    const cpu_result = try alloc.alloc(f32, out_len);
    defer alloc.free(cpu_result);
    const gpu_result = try alloc.alloc(f32, out_len);
    defer alloc.free(gpu_result);
    try runOnBothBackendsWith(buildFn, cpu_result, gpu_result, opts);

    const got = nmse(cpu_result, gpu_result);
    if (!(got <= max_nmse)) {
        std.debug.print("nmse {d} exceeds {d}\n", .{ got, max_nmse });
        return error.TestUnexpectedResult;
    }
}

/// Like `expectGpuMatchesCpu` but for i32 outputs: negative i32 bit patterns
/// reinterpret as NaN through the f32 harness (NaN != NaN), so compare exactly
/// as integers instead.
fn expectGpuMatchesCpuI32(comptime buildFn: fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg, out_len: usize) !void {
    const alloc = std.testing.allocator;

    var device = try testGpu();
    defer device.deinit();
    var gb = gpu.GpuBackend.init(alloc, &device);
    defer gb.deinit();

    const cpu_result = try alloc.alloc(i32, out_len);
    defer alloc.free(cpu_result);
    const gpu_result = try alloc.alloc(i32, out_len);
    defer alloc.free(gpu_result);

    {
        var mgr = StorageManager.init(alloc);
        defer mgr.deinit();
        var built = try buildFn(alloc, &mgr);
        defer built.prog.deinit();
        var cpu = aion.cpu.CpuBackend.init(alloc);
        defer cpu.deinit();
        try aion.program.materializeOnHost(&mgr, &built.prog);
        try cpu.backend().executeProgram(&built.prog, mgr.tensorStore());
        try mgr.readToPackedScalar(built.out, std.mem.sliceAsBytes(cpu_result));
    }
    {
        var mgr = StorageManager.init(alloc);
        defer mgr.deinit();
        var built = try buildFn(alloc, &mgr);
        defer built.prog.deinit();
        try placeProgramOnGpu(&mgr, &built.prog, &gb);
        try gb.backend().executeProgram(&built.prog, mgr.tensorStore());
        try readPlacedOutput(&mgr, built.out, std.mem.sliceAsBytes(gpu_result));
    }

    for (cpu_result, gpu_result, 0..) |cv, gv, i| {
        std.testing.expectEqual(cv, gv) catch |e| {
            std.debug.print("i32 mismatch at [{d}]: cpu={d} gpu={d}\n", .{ i, cv, gv });
            return e;
        };
    }
}

/// Create an f32 input tensor with a deterministic value pattern, bound to a
/// fresh graph input value.
fn makeInput(g: *Graph, mgr: *StorageManager, shape: []const usize, seed: u32) !aion.graph.ValueId {
    const id = try mgr.createTensor(.f32, shape, .{});
    var n: usize = 1;
    for (shape) |d| n *= d;
    const data = try mgr.allocator.alloc(f32, n);
    defer mgr.allocator.free(data);
    for (data, 0..) |*v, i| {
        const k: u32 = @intCast((i * 2654435761 + seed) % 1000);
        v.* = (@as(f32, @floatFromInt(k)) - 500.0) * 0.004; // [-2, 2)
    }
    try mgr.writeFromPackedScalar(id, std.mem.sliceAsBytes(data));
    const v = try g.addInput(.f32, shape);
    try g.bindExternal(v, id);
    return v;
}

fn finishProg(alloc: std.mem.Allocator, g: *Graph, mgr: *StorageManager, out_v: aion.graph.ValueId) !BuiltProg {
    try g.setOutputs(&[_]aion.graph.ValueId{out_v});
    const prog = try aion.program.compileGraph(alloc, g, mgr, .init(.{ .kind = .gpu }, .row_major));
    return .{ .prog = prog, .out = prog.outputs[0] };
}

// Row-wise op shapes: 48 rows of 64 columns — exercises the workgroup reduction
// (rows wider than one 256-thread sweep are covered by the wide-row tests).
const RW_M = 48;
const RW_N = 64;

fn buildSoftmax(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const av = try makeInput(&g, mgr, &.{ RW_M, RW_N }, 1);
    const out = try g.addSoftmax(av, -1);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: softmax (last axis) matches CPU" {
    try expectGpuMatchesCpu(buildSoftmax, RW_M * RW_N, 1e-5);
}

fn buildSoftmaxWide(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInput(&g, mgr, &.{ 5, 8203 }, 214);
    return finishProg(alloc, &g, mgr, try g.addSoftmax(x, -1));
}

test "gpu backend: softmax over wide rows matches CPU" {
    try expectGpuMatchesCpu(buildSoftmaxWide, 5 * 8203, 2e-5);
}

fn buildRMSNorm(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const xv = try makeInput(&g, mgr, &.{ RW_M, RW_N }, 2);
    const gv = try makeInput(&g, mgr, &.{RW_N}, 3);
    const bv = try makeInput(&g, mgr, &.{RW_N}, 4);
    const out = try g.addRMSNorm(xv, gv, bv, 1e-5, &.{RW_N});
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: rmsnorm matches CPU" {
    try expectGpuMatchesCpu(buildRMSNorm, RW_M * RW_N, 1e-4);
}

/// Residual + RMSNorm, the pattern `opt/fuse_steps.zig` fuses into one step.
///
/// This is a stronger check than it looks. The pass is GPU-only, so the CPU side
/// of the comparison runs the UNFUSED norm-then-add pair while the GPU runs the single
/// fused kernel — the assertion is exactly "fusing changed nothing".
fn buildResidualRMSNorm(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const res = try makeInput(&g, mgr, &.{ RW_M, RW_N }, 7);
    const xv = try makeInput(&g, mgr, &.{ RW_M, RW_N }, 2);
    const gv = try makeInput(&g, mgr, &.{RW_N}, 3);
    const bv = try makeInput(&g, mgr, &.{RW_N}, 4);
    const normed = try g.addRMSNorm(xv, gv, bv, 1e-6, &.{RW_N});
    const out = try g.addElemwiseBinary(.add, res, normed);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: residual + rmsnorm (step-fused) matches CPU" {
    try expectGpuMatchesCpu(buildResidualRMSNorm, RW_M * RW_N, 1e-4);
}

/// Gated activation `act(a) * b`, spelled out as a unary and a multiply.
///
/// Two things at once. `opt/fuse_steps.zig` is GPU-only, so the GPU runs the single
/// fused `gate_*` kernel while the CPU runs the unfused `Unary` + `mul` pair — the
/// assertion is "fusing changed nothing". And the activation is a parameter of the op, so
/// the same test covers every gate by varying it: GEGLU here, SwiGLU below.
fn buildGatePattern(comptime act: aion.types.UnaryOp) fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg {
    return struct {
        fn build(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
            var g = Graph.init(alloc);
            defer g.deinit();
            const xv = try makeInput(&g, mgr, &.{ RW_M, RW_N }, 11);
            const yv = try makeInput(&g, mgr, &.{ RW_M, RW_N }, 12);
            const out = try g.addElemwiseBinary(.mul, try g.addUnary(act, xv), yv);
            return finishProg(alloc, &g, mgr, out);
        }
    }.build;
}

test "gpu backend: gelu gate (step-fused) matches CPU" {
    try expectGpuMatchesCpu(buildGatePattern(.gelu), RW_M * RW_N, 1e-4);
}

test "gpu backend: silu gate (step-fused) matches CPU" {
    try expectGpuMatchesCpu(buildGatePattern(.silu), RW_M * RW_N, 1e-4);
}

fn buildRMSNormWide(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const width = 8203;
    const x = try makeInput(&g, mgr, &.{ 5, width }, 215);
    const gamma = try makeInput(&g, mgr, &.{width}, 216);
    const beta = try makeInput(&g, mgr, &.{width}, 217);
    return finishProg(alloc, &g, mgr, try g.addRMSNorm(x, gamma, beta, 1e-5, &.{width}));
}

test "gpu backend: rmsnorm over wide rows matches CPU" {
    try expectGpuMatchesCpu(buildRMSNormWide, 5 * 8203, 3e-4);
}

fn buildLayerNorm(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const xv = try makeInput(&g, mgr, &.{ RW_M, RW_N }, 5);
    const gv = try makeInput(&g, mgr, &.{RW_N}, 6);
    const bv = try makeInput(&g, mgr, &.{RW_N}, 7);
    const out = try g.addLayerNorm(xv, gv, bv, 1e-5, &.{RW_N});
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: layernorm matches CPU" {
    try expectGpuMatchesCpu(buildLayerNorm, RW_M * RW_N, 1e-4);
}

fn buildLayerNormWide(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const width = 8203;
    const x = try makeInput(&g, mgr, &.{ 5, width }, 218);
    const gamma = try makeInput(&g, mgr, &.{width}, 219);
    const beta = try makeInput(&g, mgr, &.{width}, 220);
    return finishProg(alloc, &g, mgr, try g.addLayerNorm(x, gamma, beta, 1e-5, &.{width}));
}

test "gpu backend: layernorm over wide rows matches CPU" {
    try expectGpuMatchesCpu(buildLayerNormWide, 5 * 8203, 3e-4);
}

// The RNNT decoder's state gate (`sel_row`): keep + (take-keep)*emit, done via
// reshape [1,H]->[H,1], multiply by scalar emit [1], reshape back, add. This is
// the exact op chain the in-graph loop runs every iteration for h0/c0/h1/c1.
// `emit` (0 or 1) is baked into the b input's data seed.
fn buildSelRow(alloc: std.mem.Allocator, mgr: *StorageManager, emit: f32) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const H: usize = 640;
    const keep = try makeInput(&g, mgr, &.{ 1, H }, 40);
    const take = try makeInput(&g, mgr, &.{ 1, H }, 41);
    const emit_id = try mgr.createTensor(.f32, &.{1}, .{});
    try mgr.writeFromPackedScalar(emit_id, std.mem.sliceAsBytes(&[_]f32{emit}));
    const emit_f = try g.addInput(.f32, &.{1});
    try g.bindExternal(emit_f, emit_id);

    const diff = try g.addElemwiseBinary(.sub, take, keep); // [1,H]
    const diff_c = try g.addViewReshape(diff, &.{ H, 1 }); // [H,1]
    const scaled_c = try g.addElemwiseBinary(.mul, diff_c, emit_f); // [H,1]
    const scaled = try g.addViewReshape(scaled_c, &.{ 1, H }); // [1,H]
    const out = try g.addElemwiseBinary(.add, keep, scaled); // [1,H]
    return finishProg(alloc, &g, mgr, out);
}
fn buildSelRowEmit(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildSelRow(alloc, mgr, 1.0);
}
fn buildSelRowKeep(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildSelRow(alloc, mgr, 0.0);
}
test "gpu backend: sel_row state gate (emit=1) matches CPU" {
    try expectGpuMatchesCpu(buildSelRowEmit, 640, 1e-5);
}
test "gpu backend: sel_row state gate (emit=0) matches CPU" {
    try expectGpuMatchesCpu(buildSelRowKeep, 640, 1e-5);
}

fn buildBroadcast(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const av = try makeInput(&g, mgr, &.{ 96, 64 }, 8);
    const bv = try makeInput(&g, mgr, &.{64}, 9);
    const out = try g.addElemwiseBinary(.mul, av, bv);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: broadcast-last-dim binary matches CPU" {
    try expectGpuMatchesCpu(buildBroadcast, 96 * 64, 1e-6);
}

fn buildGeneralBroadcast(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const av = try makeInput(&g, mgr, &.{ 2, 1, 5 }, 210);
    const bv = try makeInput(&g, mgr, &.{ 1, 3, 1 }, 211);
    const out = try g.addElemwiseBinary(.sub, av, bv);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: general right-aligned broadcast matches CPU" {
    try expectGpuMatchesCpu(buildGeneralBroadcast, 2 * 3 * 5, 1e-6);
}

// Past 2^21 elements the dispatch is capped below one invocation per element, so
// the kernel must loop: a per-row scale, as a model's embedding mask applies.
fn buildLargeBroadcast(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const av = try makeInput(&g, mgr, &.{ 1, 2100, 1024 }, 212);
    const bv = try makeInput(&g, mgr, &.{ 1, 2100, 1 }, 213);
    const out = try g.addElemwiseBinary(.mul, av, bv);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: general broadcast past the dispatch cap matches CPU" {
    try expectGpuMatchesCpu(buildLargeBroadcast, 2100 * 1024, 1e-6);
}

fn buildReduceAxis(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const av = try makeInput(&g, mgr, &.{ 32, 48 }, 10);
    const out = try g.addReduceAxis(.mean, av, -1);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: reduce-axis mean matches CPU" {
    try expectGpuMatchesCpu(buildReduceAxis, 32, 1e-5);
}

fn buildReduceAxisI32Sum(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // Harrier derives valid sequence lengths by summing this exact kind of
    // i32 attention mask along its last axis.
    const mask = try makeInputI32Pattern(&g, mgr, &.{ 5, 23 }, 261);
    return finishProg(alloc, &g, mgr, try g.addReduceAxis(.sum, mask, -1));
}

test "gpu backend: reduce-axis sum (i32 attention mask) matches CPU" {
    try expectGpuMatchesCpuI32(buildReduceAxisI32Sum, 5);
}

fn buildReduceAxisWideMean(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // Wider than one 256-thread sweep, and not a multiple of it.
    const av = try makeInput(&g, mgr, &.{ 7, 8203 }, 212);
    const out = try g.addReduceAxis(.mean, av, -1);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: reduce-axis mean over wide rows matches CPU" {
    try expectGpuMatchesCpu(buildReduceAxisWideMean, 7, 2e-5);
}

fn buildReduceAxisWideSum(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const av = try makeInput(&g, mgr, &.{ 7, 8203 }, 213);
    const out = try g.addReduceAxis(.sum, av, -1);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: reduce-axis sum over wide rows matches CPU" {
    try expectGpuMatchesCpu(buildReduceAxisWideSum, 7, 2e-3);
}

fn buildReduceAxisVectorWide(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInput(&g, mgr, &.{8203}, 224);
    return finishProg(alloc, &g, mgr, try g.addReduceAxis(.mean, x, -1));
}

test "gpu backend: reduce-axis over a long vector matches CPU" {
    try expectGpuMatchesCpu(buildReduceAxisVectorWide, 1, 2e-5);
}

fn buildReduceAll(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const av = try makeInput(&g, mgr, &.{ 32, 48 }, 11);
    const out = try g.addReduce(.sum, av);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: reduce-all sum matches CPU" {
    try expectGpuMatchesCpu(buildReduceAll, 1, 1e-3);
}

fn buildReduceAllTwoStageSum(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInput(&g, mgr, &.{ 3, 5000 }, 221);
    return finishProg(alloc, &g, mgr, try g.addReduce(.sum, x));
}

test "gpu backend: reduce-all sum over a two-stage size matches CPU" {
    try expectGpuMatchesCpu(buildReduceAllTwoStageSum, 1, 2e-2);
}

fn buildReduceAllTwoStageMean(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInput(&g, mgr, &.{ 3, 5000 }, 222);
    return finishProg(alloc, &g, mgr, try g.addReduce(.mean, x));
}

test "gpu backend: reduce-all mean over a two-stage size matches CPU" {
    try expectGpuMatchesCpu(buildReduceAllTwoStageMean, 1, 2e-5);
}

fn buildCopy(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const av = try makeInput(&g, mgr, &.{ 64, 32 }, 12);
    const relu = try g.addRelu(av);
    const out = try g.addCopy(relu);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: copy (buffer-to-buffer) matches CPU" {
    try expectGpuMatchesCpu(buildCopy, 64 * 32, 0.0);
}

// ---- MatMulNT (q8_0 / f32 weights) ------------------------------------------

/// Pack f32 rows [n, k] into q8_0 blocks (f16 scale + 32 i8 per 32 elems).
fn packQ8(alloc: std.mem.Allocator, vals: []const f32, n: usize, k: usize) ![]u8 {
    const bpr = k / 32;
    const out = try alloc.alloc(u8, n * bpr * 34);
    for (0..n) |row| {
        for (0..bpr) |blk| {
            const src = vals[row * k + blk * 32 ..][0..32];
            var absmax: f32 = 0;
            for (src) |v| absmax = @max(absmax, @abs(v));
            const scale: f32 = if (absmax == 0) 1.0 else absmax / 127.0;
            const inv: f32 = if (absmax == 0) 0 else 1.0 / scale;
            const off = (row * bpr + blk) * 34;
            std.mem.writeInt(u16, out[off..][0..2], @bitCast(@as(f16, @floatCast(scale))), .little);
            for (src, 0..) |v, i| {
                const q: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(v * inv))), -128, 127);
                out[off + 2 + i] = @bitCast(@as(i8, @intCast(q)));
            }
        }
    }
    return out;
}

/// Build `C = A @ B^T` with A f32 [m,k] and B [n,k], in q8_0 or f32.
fn buildNt(alloc: std.mem.Allocator, mgr: *StorageManager, m: usize, k: usize, n: usize, q8: bool) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();

    const av = try makeInput(&g, mgr, &.{ m, k }, 20);

    const b_vals = try alloc.alloc(f32, n * k);
    defer alloc.free(b_vals);
    for (b_vals, 0..) |*v, i| {
        const p: u32 = @intCast((i * 2654435761 + 21) % 1000);
        v.* = (@as(f32, @floatFromInt(p)) - 500.0) * 0.004;
    }

    var bv: aion.graph.ValueId = undefined;
    if (q8) {
        const packed_b = try packQ8(alloc, b_vals, n, k);
        defer alloc.free(packed_b);
        const b_id = try mgr.createTensor(.q8_0, &.{ n, k }, .{ .quant_axis = 1 });
        try mgr.writeFromPackedQuant(b_id, packed_b);
        bv = try g.addInput(.q8_0, &.{ n, k });
        try g.bindExternal(bv, b_id);
    } else {
        const b_id = try mgr.createTensor(.f32, &.{ n, k }, .{});
        try mgr.writeFromPackedScalar(b_id, std.mem.sliceAsBytes(b_vals));
        bv = try g.addInput(.f32, &.{ n, k });
        try g.bindExternal(bv, b_id);
    }

    const cv = try g.addMatMul(av, try g.addViewPermute(bv, &.{ 1, 0 }), 1.0, 0.0);
    return finishProg(alloc, &g, mgr, cv);
}

// M == 1 exercises the GEMV kernel; K = 128 → 2 block pairs/row for q8; n = 100
// is not a multiple of the GEMV's rows per workgroup.
fn buildNtQ8Gemv(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNt(alloc, mgr, 1, 128, 100, true);
}
/// What the CPU and GPU q8 NT kernels may differ by, as NMSE.
///
/// They quantize different operands: the CPU one, at its default int8 setting,
/// takes A to int8 so its inner product is a byte dot, while the GPU one
/// dequantizes B into f32. So the gap is one operand's quantization: one q8 value
/// off by one is a step of `2 / 2^7` against a block max, that error squared
/// because NMSE is squared, over the mean square of a K-term sum (~0.25 per term).
fn ntQ8MaxNmse(k: usize) f64 {
    const step: f64 = 2.0 / 128.0;
    return (step * step) / (0.25 * @as(f64, @floatFromInt(k)));
}

/// An NT q8 matmul compiled the way a GPU device lays weights out: the target asks
/// for the GPU's grouped order, so the layout pass re-lays B and the GPU reads it coalesced.
fn buildNtLanes(alloc: std.mem.Allocator, mgr: *StorageManager, m: usize, k: usize, n: usize) !BuiltProg {
    return buildNtLanesScaled(alloc, mgr, m, k, n, 1.0);
}

/// `buildNtLanes` with the product scaled by `alpha`.
fn buildNtLanesScaled(alloc: std.mem.Allocator, mgr: *StorageManager, m: usize, k: usize, n: usize, alpha: f32) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const av = try makeInput(&g, mgr, &.{ m, k }, 20);
    const b_vals = try alloc.alloc(f32, n * k);
    defer alloc.free(b_vals);
    for (b_vals, 0..) |*v, i| {
        const p: u32 = @intCast((i * 2654435761 + 21) % 1000);
        v.* = (@as(f32, @floatFromInt(p)) - 500.0) * 0.004;
    }
    const packed_b = try packQ8(alloc, b_vals, n, k);
    defer alloc.free(packed_b);
    const b_id = try mgr.createTensor(.q8_0, &.{ n, k }, .{ .quant_axis = 1 });
    try mgr.writeFromPackedQuant(b_id, packed_b);
    const bv = try g.addInput(.q8_0, &.{ n, k });
    try g.bindExternal(bv, b_id);
    try g.setOutputs(&[_]aion.graph.ValueId{try g.addMatMul(av, try g.addViewPermute(bv, &.{ 1, 0 }), alpha, 0.0)});

    const order = gpu.GpuBackend.quant_block_order;
    const prog = try aion.program.compileGraph(alloc, &g, mgr, .init(.{ .kind = .gpu }, order));
    for (prog.steps) |step| switch (step.op) {
        .MatMulNT => |st| try std.testing.expectEqual(order, (try mgr.getConst(st.b)).block_order),
        else => {},
    };
    return .{ .prog = prog, .out = prog.outputs[0] };
}

// 2048 rows are 64 groups (the 8-slice GEMV); 64 rows are 2 (the 32-slice one);
// M = 24 runs that GEMV once per row and M = 40 dequantizes the grouped B for the
// GEMM, or both take short blocks where the device has 8x8 f32 tiles; M = 100
// against 96 rows of B takes the matrix-tile GEMM where the device has it, its
// last block sliding back both ways (neither is a whole number of 64-blocks).
fn buildNtLanesGemv(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNtLanes(alloc, mgr, 1, 96, 2048);
}
fn buildNtLanesGemvNarrow(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNtLanes(alloc, mgr, 1, 96, 64);
}
fn buildNtLanesGemvRows(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNtLanes(alloc, mgr, 24, 96, 64);
}
fn buildNtLanesGemm(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNtLanes(alloc, mgr, 40, 96, 64);
}
fn buildNtLanesTiles(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNtLanes(alloc, mgr, 100, 96, 96);
}
// M = 200 against 160 rows of B takes the f16 matrix-tile GEMM (128 x 128 blocks)
// where the device has it, its last block sliding back both ways.
fn buildNtLanesTilesF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNtLanes(alloc, mgr, 200, 96, 160);
}
test "gpu backend: matmul NT q8_0 on f16 matrix tiles matches CPU" {
    try expectGpuMatchesCpuNmseWith(buildNtLanesTilesF16, 200 * 160, ntQ8MaxNmse(96), .{ .f16_tiles = .require, .inspect = expectMx16Ran });
}

// Every f16-tile block, pinned in turn, over 37 q8 blocks of K: few enough
// workgroups that K splits, into uneven splits whose last one ends in a part
// stage. Tall blocks take M = 200 against 160 rows of B (both slide back);
// short ones M = 21 (a partial block at every height) and M = 3 (shorter than
// all) against 192.
const NT_SPLIT_K: usize = 37 * 32;
fn buildNtLanesSplitTall(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNtLanes(alloc, mgr, 200, NT_SPLIT_K, 160);
}
fn buildNtLanesSplitShort(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNtLanes(alloc, mgr, 21, NT_SPLIT_K, 192);
}
fn buildNtLanesSplitShortest(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNtLanes(alloc, mgr, 3, NT_SPLIT_K, 192);
}
test "gpu backend: matmul NT q8_0 on every f16-tile block, K split, matches CPU" {
    const max_nmse = ntQ8MaxNmse(NT_SPLIT_K);
    inline for (matmul_q8_mx16.configs, 0..) |cfg, idx| {
        const opts: RunOpts = .{ .f16_tiles = .require, .tune_pin = idx, .inspect = expectMx16SplitRan(cfg) };
        if (cfg.staged()) {
            try expectGpuMatchesCpuNmseWith(buildNtLanesSplitShort, 21 * 192, max_nmse, opts);
            try expectGpuMatchesCpuNmseWith(buildNtLanesSplitShortest, 3 * 192, max_nmse, opts);
        } else {
            try expectGpuMatchesCpuNmseWith(buildNtLanesSplitTall, 200 * 160, max_nmse, opts);
        }
    }
}

// A scaled product cannot store tiles straight to C, so even M = 100 takes a
// short f16-tile block, whose way out scales.
fn buildNtLanesScaledTiles(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNtLanesScaled(alloc, mgr, 100, 96, 96, 0.5);
}
test "gpu backend: scaled matmul NT q8_0 on short f16-tile blocks matches CPU" {
    try expectGpuMatchesCpuNmseWith(buildNtLanesScaledTiles, 100 * 96, ntQ8MaxNmse(96), .{ .f16_tiles = .require, .inspect = expectMx16Ran });
}

/// The product ran on `cfg`'s f16-tile kernel, its K split and reduced.
fn expectMx16SplitRan(comptime cfg: matmul_q8_mx16.Config) fn (*const gpu.GpuBackend) anyerror!void {
    return struct {
        fn check(gb: *const gpu.GpuBackend) !void {
            if (!gb.pipes.modules.contains(matmul_q8_mx16.kernelName(cfg))) return error.TestExpectedMx16Config;
            if (!gb.pipes.modules.contains("split_k_reduce")) return error.TestExpectedSplitK;
        }
    }.check;
}

// Fewer than 64 rows of A take a short block on 8x8 f32 tiles, each pinned in
// turn: M = 21 leaves a partial block at every height and is shorter than the
// 32-row one, M = 3 shorter than all; 192 rows of B slide the 128-wide block back.
fn buildNtLanesShort(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNtLanes(alloc, mgr, 21, 96, 192);
}
fn buildNtLanesShortest(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNtLanes(alloc, mgr, 3, 96, 192);
}
test "gpu backend: matmul NT q8_0 on every short 8x8-tile block matches CPU" {
    inline for (matmul_q8_mx.configs, 0..) |cfg, idx| {
        if (cfg.bm >= 64) continue;
        const opts: RunOpts = .{ .matrix_tiles = true, .tune_pin = idx, .inspect = expectMxRan(cfg) };
        try expectGpuMatchesCpuNmseWith(buildNtLanesShort, 21 * 192, ntQ8MaxNmse(96), opts);
        try expectGpuMatchesCpuNmseWith(buildNtLanesShortest, 3 * 192, ntQ8MaxNmse(96), opts);
    }
}

/// The product ran on `cfg`'s 8x8-tile kernel.
fn expectMxRan(comptime cfg: matmul_q8_mx.Config) fn (*const gpu.GpuBackend) anyerror!void {
    return struct {
        fn check(gb: *const gpu.GpuBackend) !void {
            const name = std.fmt.comptimePrint("matmul_q8_mx_{d}x{d}_{d}x{d}", .{ cfg.bm, cfg.bn, cfg.sgm, cfg.sgn });
            if (gb.pipes.modules.contains(name)) return;
            return error.TestExpectedMxConfig;
        }
    }.check;
}

/// The product ran on the f16 tiles, not a fallback.
fn expectMx16Ran(gb: *const gpu.GpuBackend) !void {
    var it = gb.pipes.modules.keyIterator();
    while (it.next()) |name| {
        if (std.mem.startsWith(u8, name.*, "matmul_q8_mx16_")) return;
    }
    return error.TestExpectedMx16;
}

test "gpu backend: matmul NT q8_0 in the GPU's grouped order matches CPU" {
    try expectGpuMatchesCpuNmse(buildNtLanesGemv, 2048, ntQ8MaxNmse(96));
    try expectGpuMatchesCpuNmse(buildNtLanesGemvNarrow, 64, ntQ8MaxNmse(96));
    try expectGpuMatchesCpuNmse(buildNtLanesGemvRows, 24 * 64, ntQ8MaxNmse(96));
    try expectGpuMatchesCpuNmse(buildNtLanesGemm, 40 * 64, ntQ8MaxNmse(96));
    try expectGpuMatchesCpuNmse(buildNtLanesTiles, 100 * 96, ntQ8MaxNmse(96));
}

test "gpu backend: matmul NT q8_0 matvec (M=1) matches CPU" {
    try expectGpuMatchesCpuNmse(buildNtQ8Gemv, 100, ntQ8MaxNmse(128));
}

// A small M > 1 runs the matvec once per row of A.
fn buildNtQ8GemvRows(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNt(alloc, mgr, 3, 128, 100, true);
}
test "gpu backend: matmul NT q8_0 matvec per row (M=3) matches CPU" {
    try expectGpuMatchesCpuNmse(buildNtQ8GemvRows, 3 * 100, ntQ8MaxNmse(128));
}

// A larger M exercises the dequant-to-scratch + f32 GEMM path (single edge-sized
// output block under the 128x128 bounds-checked config).
fn buildNtQ8Gemm(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNt(alloc, mgr, 40, 128, 100, true);
}
test "gpu backend: matmul NT q8_0 GEMM (M=40) matches CPU" {
    try expectGpuMatchesCpuNmse(buildNtQ8Gemm, 40 * 100, ntQ8MaxNmse(128));
}

fn buildNtF32Gemv(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNt(alloc, mgr, 1, 64, 50, false);
}
test "gpu backend: matmul NT f32 matvec (M=1) matches CPU" {
    try expectGpuMatchesCpu(buildNtF32Gemv, 50, 1e-4);
}

fn buildNtF32GemvRows(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNt(alloc, mgr, 16, 64, 50, false);
}
test "gpu backend: matmul NT f32 matvec per row (M=16) matches CPU" {
    try expectGpuMatchesCpu(buildNtF32GemvRows, 16 * 50, 1e-4);
}

fn buildNtF32Gemm(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNt(alloc, mgr, 24, 64, 50, false);
}
test "gpu backend: matmul NT f32 GEMM (M=24) matches CPU" {
    try expectGpuMatchesCpu(buildNtF32Gemm, 24 * 50, 1e-4);
}

// Edge tiles on both sides of C, and a K that is no whole number of vec4s, so only
// the scalar rows-B config is eligible; at M == 1 too, which the GEMV cannot take.
fn buildNtF32GemmEdges(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNt(alloc, mgr, 37, 70, 45, false);
}
fn buildNtF32OddK(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNt(alloc, mgr, 1, 70, 45, false);
}
fn buildNtF32GemmAligned(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNt(alloc, mgr, 128, 256, 128, false);
}
test "gpu backend: matmul NT f32 GEMM over B's rows matches CPU at edges and aligned" {
    try expectGpuMatchesCpu(buildNtF32GemmEdges, 37 * 45, 1e-4);
    try expectGpuMatchesCpu(buildNtF32OddK, 45, 1e-4);
    try expectGpuMatchesCpu(buildNtF32GemmAligned, 128 * 128, 1e-3);
}

// The same products on matrix tiles: B's rows are read as a tile's columns, and
// a dequantized B as the plain GEMM's. M = 24 leaves only the 8-row block.
fn buildNtF32MatrixEdges(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNt(alloc, mgr, 45, 64, 70, false);
}
fn buildNtF32MatrixShort(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNt(alloc, mgr, 24, 64, 40, false);
}
test "gpu backend: matmul NT on matrix tiles matches CPU" {
    const tiles: RunOpts = .{ .matrix_tiles = true };
    try expectGpuMatchesCpuWith(buildNtF32MatrixEdges, 45 * 70, 1e-4, tiles);
    try expectGpuMatchesCpuWith(buildNtF32MatrixShort, 24 * 40, 1e-4, tiles);
    try expectGpuMatchesCpuWith(buildNtF32GemmAligned, 128 * 128, 1e-3, tiles);
    try expectGpuMatchesCpuNmseWith(buildNtQ8Gemm, 40 * 100, ntQ8MaxNmse(128), tiles);
    try expectGpuMatchesCpuNmseWith(buildNtLanesGemm, 40 * 64, ntQ8MaxNmse(96), tiles);
}

/// `a_shape` @ `b_shape` in f16, or `b_shape` transposed, read back as f32.
fn buildMatmulF16(comptime a_shape: []const usize, comptime b_shape: []const usize, comptime nt: bool) fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg {
    return struct {
        fn build(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
            var g = Graph.init(alloc);
            defer g.deinit();
            const a = try g.addCast(try makeInput(&g, mgr, a_shape, 96), .f16);
            const b = try g.addCast(try makeInput(&g, mgr, b_shape, 97), .f16);
            const y = try g.addMatMul(a, if (nt) try g.addViewPermute(b, &.{ 1, 0 }) else b, 0.5, 0.0);
            return finishProg(alloc, &g, mgr, try g.addCast(y, .f32));
        }
    }.build;
}

// f16 operands are read as they are, or widened first for matrix tiles, which hold
// one type only. Each output is rounded to f16 once, so the two agree to its last bit
// or so. The shapes: matvecs, whole and edge tiles, a K no vec4 divides, one B per batch.
test "gpu backend: f16 matmul matches CPU" {
    inline for (.{ false, true }) |tiles| {
        const opts: RunOpts = .{ .matrix_tiles = tiles };
        try expectGpuMatchesCpuNmseWith(buildMatmulF16(&.{ 1, 64 }, &.{ 64, 48 }, false), 48, 1e-6, opts);
        try expectGpuMatchesCpuNmseWith(buildMatmulF16(&.{ 1, 70 }, &.{ 70, 45 }, false), 45, 1e-6, opts);
        try expectGpuMatchesCpuNmseWith(buildMatmulF16(&.{ 45, 64 }, &.{ 64, 70 }, false), 45 * 70, 1e-6, opts);
        try expectGpuMatchesCpuNmseWith(buildMatmulF16(&.{ 37, 70 }, &.{ 70, 45 }, false), 37 * 45, 1e-6, opts);
        try expectGpuMatchesCpuNmseWith(buildMatmulF16(&.{ 3, 40, 32 }, &.{ 3, 32, 40 }, false), 3 * 40 * 40, 1e-6, opts);
        try expectGpuMatchesCpuNmseWith(buildMatmulF16(&.{ 1, 64 }, &.{ 48, 64 }, true), 48, 1e-6, opts);
        try expectGpuMatchesCpuNmseWith(buildMatmulF16(&.{ 8, 64 }, &.{ 48, 64 }, true), 8 * 48, 1e-6, opts);
        try expectGpuMatchesCpuNmseWith(buildMatmulF16(&.{ 45, 64 }, &.{ 70, 64 }, true), 45 * 70, 1e-6, opts);
        try expectGpuMatchesCpuNmseWith(buildMatmulF16(&.{ 37, 70 }, &.{ 45, 70 }, true), 37 * 45, 1e-6, opts);
    }
}

// B [200, 64] f32 is 50 KiB. Under a 16 KiB binding limit it is placed as 32-row
// chunks (the last one 8 rows), each writing its columns of the one C.
fn buildNtF32ChunkedGemv(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNt(alloc, mgr, 1, 64, 200, false);
}
fn buildNtF32ChunkedGemvRows(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNt(alloc, mgr, 5, 64, 200, false);
}
fn buildNtF32ChunkedGemm(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildNt(alloc, mgr, 20, 64, 200, false);
}
test "gpu backend: matmul NT over a chunked weight matches CPU" {
    try expectGpuMatchesCpuChunked(buildNtF32ChunkedGemv, 200, 1e-4, 16 << 10);
    try expectGpuMatchesCpuChunked(buildNtF32ChunkedGemvRows, 5 * 200, 1e-4, 16 << 10);
    try expectGpuMatchesCpuChunked(buildNtF32ChunkedGemm, 20 * 200, 1e-4, 16 << 10);
}

// ---- MatMul (plain, K-major q8_0 B) — the Gemma decode GEMV -----------------

/// Pack f32 [k, n] (row-major) into q8_0 blocks quantized ALONG K: block
/// grid [k/32, n], row-major, block (bk, col) holds B[bk*32 .. +31, col]. This
/// is the layout `matmul_gemv.wgsl` / `q8_kmajor_to_f32` consume.
fn packQ8Kmajor(alloc: std.mem.Allocator, vals: []const f32, k: usize, n: usize) ![]u8 {
    const bpr = k / 32;
    const out = try alloc.alloc(u8, bpr * n * 34);
    for (0..bpr) |bk| {
        for (0..n) |col| {
            var absmax: f32 = 0;
            for (0..32) |kk| absmax = @max(absmax, @abs(vals[(bk * 32 + kk) * n + col]));
            const scale: f32 = if (absmax == 0) 1.0 else absmax / 127.0;
            const inv: f32 = if (absmax == 0) 0 else 1.0 / scale;
            const off = (bk * n + col) * 34;
            std.mem.writeInt(u16, out[off..][0..2], @bitCast(@as(f16, @floatCast(scale))), .little);
            for (0..32) |kk| {
                const v = vals[(bk * 32 + kk) * n + col];
                const q: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(v * inv))), -128, 127);
                out[off + 2 + kk] = @bitCast(@as(i8, @intCast(q)));
            }
        }
    }
    return out;
}

// The fused GEMV computes `f32 activation · dequant(B)` — the exact same thing
// the (production-validated) dequant→GEMM path does. We validate it against a
// host-computed dequant reference rather than the CPU backend: for these small
// test shapes the CPU routes M==1 through an int8-GEMM that quantizes the
// activation too (a *different*, lossier algorithm), so a CPU cross-check would
// compare apples to oranges. On real Gemma shapes the CPU uses the f32-A path.
fn expectQ8KMajorGemvShape(
    alloc: std.mem.Allocator,
    batch: usize,
    k: usize,
    n: usize,
    batched_activation: bool,
    tol: f32,
) !void {
    var device = try testGpu();
    defer device.deinit();
    var gb = gpu.GpuBackend.init(alloc, &device);
    defer gb.deinit();

    const a = try alloc.alloc(f32, batch * k);
    defer alloc.free(a);
    for (a, 0..) |*v, i| {
        const kk: u32 = @intCast((i * 2654435761 + 20) % 1000);
        v.* = (@as(f32, @floatFromInt(kk)) - 500.0) * 0.004;
    }
    const b = try alloc.alloc(f32, k * n);
    defer alloc.free(b);
    for (b, 0..) |*v, i| {
        const p: u32 = @intCast((i * 2654435761 + 21) % 1000);
        v.* = (@as(f32, @floatFromInt(p)) - 500.0) * 0.004;
    }
    const packed_b = try packQ8Kmajor(alloc, b, k, n);
    defer alloc.free(packed_b);

    // Host reference: f32 A · dequant(B), per output column.
    const ref = try alloc.alloc(f32, batch * n);
    defer alloc.free(ref);
    for (0..batch) |row| {
        for (0..n) |col| {
            var acc: f32 = 0;
            for (0..k / 32) |bk| {
                const off = (bk * n + col) * 34;
                const scale: f32 = @as(f16, @bitCast(std.mem.readInt(u16, packed_b[off..][0..2], .little)));
                for (0..32) |kk| {
                    const q: i8 = @bitCast(packed_b[off + 2 + kk]);
                    acc += a[row * k + bk * 32 + kk] * (@as(f32, @floatFromInt(q)) * scale);
                }
            }
            ref[row * n + col] = acc;
        }
    }

    var mgr = StorageManager.init(alloc);
    defer mgr.deinit();
    var g = Graph.init(alloc);
    defer g.deinit();
    const a_shape: []const usize = if (batched_activation) &.{ batch, 1, k } else &.{ 1, k };
    const a_id = try mgr.createTensor(.f32, a_shape, .{});
    try mgr.writeFromPackedScalar(a_id, std.mem.sliceAsBytes(a));
    const av = try g.addInput(.f32, a_shape);
    try g.bindExternal(av, a_id);
    const b_id = try mgr.createTensor(.q8_0, &.{ k, n }, .{ .quant_axis = 0 });
    try mgr.writeFromPackedQuant(b_id, packed_b);
    const bv = try g.addInput(.q8_0, &.{ k, n });
    try g.bindExternal(bv, b_id);
    const cv = try g.addMatMul(av, bv, 1.0, 0.0);
    var built = try finishProg(alloc, &g, &mgr, cv);
    defer built.prog.deinit();

    try placeProgramOnGpu(&mgr, &built.prog, &gb);
    try gb.backend().executeProgram(&built.prog, mgr.tensorStore());
    const out = try alloc.alloc(f32, batch * n);
    defer alloc.free(out);
    try readPlacedOutput(&mgr, built.out, std.mem.sliceAsBytes(out));

    for (ref, out, 0..) |r, o, i| {
        std.testing.expectApproxEqAbs(r, o, tol) catch |e| {
            std.debug.print("q8 gemv mismatch at [{d}]: ref={d} gpu={d}\n", .{ i, r, o });
            return e;
        };
    }
}

fn expectQ8KMajorGemv(alloc: std.mem.Allocator, k: usize, n: usize, tol: f32) !void {
    return expectQ8KMajorGemvShape(alloc, 1, k, n, false, tol);
}

// K = 256 (8 blocks = one partial 16-block chunk), N = 128 (64 column pairs).
test "gpu backend: matmul q8_0 (K-major) matvec (M=1)" {
    try expectQ8KMajorGemv(std.testing.allocator, 256, 128, 1e-3);
}

test "gpu backend: batched matmul broadcasts rank-2 q8_0 weight" {
    try expectQ8KMajorGemvShape(std.testing.allocator, 2, 256, 128, true, 1e-3);
}

// K = 1024 spans multiple 16-block chunks (32 block-rows / 16 = 2 chunks) to
// exercise the shared-A chunk loop and its tail.
test "gpu backend: matmul q8_0 (K-major) matvec (M=1, multi-chunk K)" {
    try expectQ8KMajorGemv(std.testing.allocator, 1024, 128, 2e-3);
}

// Odd N exercises the per-column `gemv_q8_kmajor_odd` path (mixed block
// alignment); N=65 → columns straddle both parities.
test "gpu backend: matmul q8_0 (K-major) matvec (M=1, odd N)" {
    try expectQ8KMajorGemv(std.testing.allocator, 256, 65, 2e-3);
}

// The RNNT joint's vocab+blank projection shape (K=640, N=1025) — the blank is
// the last (odd) column, so a subtle odd-path bug would bias emit-vs-blank.
test "gpu backend: matmul q8_0 (K-major) matvec (M=1, RNNT joint shape)" {
    try expectQ8KMajorGemv(std.testing.allocator, 640, 1025, 2e-3);
}

// ---- decode ops: gather / rope / kv-append -----------------------------------

fn makeInputI32(g: *Graph, mgr: *StorageManager, shape: []const usize, vals: []const i32) !aion.graph.ValueId {
    const id = try mgr.createTensor(.i32, shape, .{});
    try mgr.writeFromPackedScalar(id, std.mem.sliceAsBytes(vals));
    const v = try g.addInput(.i32, shape);
    try g.bindExternal(v, id);
    return v;
}

// Indices deliberately hop across the table (rows 0..63), and across its halves
// when the chunked tests split it in two.
const GATHER_IDX = [_]i32{ 3, 17, 62, 0, 33, 47, 5, 18, 40, 63 };

fn buildGatherF32(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const table = try makeInput(&g, mgr, &.{ 64, 32 }, 40);
    const idx = try makeInputI32(&g, mgr, &.{ 2, 5 }, &GATHER_IDX);
    const out = try g.addGather(table, idx, 0, 0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: gather rows (f32 table) matches CPU" {
    try expectGpuMatchesCpu(buildGatherF32, 2 * 5 * 32, 0.0);
}

// The [64, 32] f32 table is 8 KiB; under a 6 KiB binding limit it is two 32-row
// (4 KiB) chunks, and the indices hop between them.
test "gpu backend: gather rows over a chunked table matches CPU" {
    try expectGpuMatchesCpuChunked(buildGatherF32, 2 * 5 * 32, 0.0, 6 << 10);
}

fn buildGatherBatched(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // axis=1 with one batch dim: out[b, k, :] = data[b, idx[b, k], :]. Each batch
    // selects from its own rows, so a kernel that ignored `b` would still match
    // on batch 0 — hence two batches with different indices.
    const data = try makeInput(&g, mgr, &.{ 2, 64, 32 }, 7);
    const idx = try makeInputI32(&g, mgr, &.{ 2, 5 }, &GATHER_IDX);
    const out = try g.addGather(data, idx, 1, 1);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: batched gather (axis 1, device-side kernel) matches CPU" {
    try expectGpuMatchesCpu(buildGatherBatched, 2 * 5 * 32, 0.0);
}

/// A long index run: many output rows per dispatch.
const LONG_IDX: [8192]i32 = blk: {
    @setEvalBranchQuota(200000);
    var a: [8192]i32 = undefined;
    for (&a, 0..) |*v, i| v.* = @intCast((i * 7 + 3) % 64);
    break :blk a;
};

// A long prefill's index run.
fn buildGatherRowsLong(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const table = try makeInput(&g, mgr, &.{ 64, 32 }, 21);
    const idx = try makeInputI32(&g, mgr, &.{ 1, 8192 }, &LONG_IDX);
    const out = try g.addGather(table, idx, 0, 0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: gather rows (long index run) matches CPU" {
    try expectGpuMatchesCpu(buildGatherRowsLong, 8192 * 32, 0.0);
}

// The copying gathers move whole 4-byte words, so they are dtype-agnostic: an
// f16 table takes the same kernel with half as many words per row. Cast in and
// back out so the harness still compares f32 (both backends round identically).
fn buildGatherRowsF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const table = try g.addCast(try makeInput(&g, mgr, &.{ 64, 32 }, 11), .f16);
    const idx = try makeInputI32(&g, mgr, &.{ 2, 5 }, &GATHER_IDX);
    const out = try g.addCast(try g.addGather(table, idx, 0, 0), .f32);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: gather rows (f16 table, device word copy) matches CPU" {
    try expectGpuMatchesCpu(buildGatherRowsF16, 2 * 5 * 32, 1e-6);
}

fn buildGatherBatchedF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const data = try g.addCast(try makeInput(&g, mgr, &.{ 2, 64, 32 }, 13), .f16);
    const idx = try makeInputI32(&g, mgr, &.{ 2, 5 }, &GATHER_IDX);
    const out = try g.addCast(try g.addGather(data, idx, 1, 1), .f32);
    return finishProg(alloc, &g, mgr, out);
}

fn buildGatherBatchedLong(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const data = try makeInput(&g, mgr, &.{ 1, 64, 32 }, 17);
    const idx = try makeInputI32(&g, mgr, &.{ 1, 8192 }, &LONG_IDX);
    const out = try g.addGather(data, idx, 1, 1);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: batched gather (long index run) matches CPU" {
    try expectGpuMatchesCpu(buildGatherBatchedLong, 8192 * 32, 0.0);
}

test "gpu backend: batched gather (f16 data, device word copy) matches CPU" {
    try expectGpuMatchesCpu(buildGatherBatchedF16, 2 * 5 * 32, 1e-6);
}

fn buildGatherQ8(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();

    const v = 64;
    const d = 128; // % 64 == 0 for the word-aligned q8 row path
    const table_vals = try alloc.alloc(f32, v * d);
    defer alloc.free(table_vals);
    for (table_vals, 0..) |*val, i| {
        const p: u32 = @intCast((i * 2654435761 + 41) % 1000);
        val.* = (@as(f32, @floatFromInt(p)) - 500.0) * 0.004;
    }
    const packed_t = try packQ8(alloc, table_vals, v, d);
    defer alloc.free(packed_t);
    const t_id = try mgr.createTensor(.q8_0, &.{ v, d }, .{ .quant_axis = 1 });
    try mgr.writeFromPackedQuant(t_id, packed_t);
    const tv = try g.addInput(.q8_0, &.{ v, d });
    try g.bindExternal(tv, t_id);

    const idx = try makeInputI32(&g, mgr, &.{ 2, 5 }, &GATHER_IDX);
    const out = try g.addGather(tv, idx, 0, 0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: gather rows (q8_0 table) matches CPU" {
    try expectGpuMatchesCpu(buildGatherQ8, 2 * 5 * 128, 1e-6);
}

// The [64, 128] q8 table is 8.5 KiB; under a 6 KiB binding limit it is two 32-row
// chunks — the shape a vocab-sized embedding table takes on a real device.
test "gpu backend: gather rows over a chunked q8_0 table matches CPU" {
    try expectGpuMatchesCpuChunked(buildGatherQ8, 2 * 5 * 128, 1e-6, 6 << 10);
}

// Regression guard for the token-doubling class: the gather index is COMPUTED ON
// DEVICE (idx = base + 0, an i32 elementwise op) rather than host-bound. The
// gather kernels read it on-GPU, so the freshly computed index — not a stale
// prior value — must feed the gather.
fn buildGatherDeviceIdx(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const table = try makeInput(&g, mgr, &.{ 64, 32 }, 41);
    const base = try makeInputI32(&g, mgr, &.{ 2, 5 }, &GATHER_IDX);
    const zero = try makeInputI32(&g, mgr, &.{ 2, 5 }, &@as([10]i32, @splat(0)));
    const idx = try g.addElemwiseBinary(.add, base, zero); // device-computed index
    const out = try g.addGather(table, idx, 0, 0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: gather rows with device-computed index matches CPU" {
    try expectGpuMatchesCpu(buildGatherDeviceIdx, 2 * 5 * 32, 0.0);
}

fn buildRope(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInput(&g, mgr, &.{ 1, 4, 2, 16 }, 42);
    const positions = try makeInputI32(&g, mgr, &.{ 1, 4 }, &.{ 0, 1, 2, 5 });
    const out = try g.addRoPE1D(x, positions, 10000.0, 1.0, 1.0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: rope matches CPU" {
    // The CPU uses a fast sincos approximation; GPU hardware sin/cos differs
    // within that approximation's error.
    try expectGpuMatchesCpu(buildRope, 1 * 4 * 2 * 16, 1e-4);
}

fn buildKVAppend(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const cache = try makeInput(&g, mgr, &.{ 1, 8, 2, 16 }, 43);
    const new_kv = try makeInput(&g, mgr, &.{ 1, 3, 2, 16 }, 44);
    const end = try makeInputI32(&g, mgr, &.{1}, &.{2});
    const out = try g.addSequenceAppend(cache, new_kv, end);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: kv-cache append matches CPU" {
    try expectGpuMatchesCpu(buildKVAppend, 1 * 2 * 8 * 16, 0.0);
}

// f32 -> f16 -> f32 round trip: exercises both cast kernels; both backends
// apply the identical f16 rounding, so outputs must match closely.
fn buildCastRoundtrip(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const av = try makeInput(&g, mgr, &.{ 32, 64 }, 30);
    const half = try g.addCast(av, .f16);
    const back = try g.addCast(half, .f32);
    return finishProg(alloc, &g, mgr, back);
}

test "gpu backend: cast f32->f16->f32 matches CPU" {
    try expectGpuMatchesCpu(buildCastRoundtrip, 32 * 64, 1e-6);
}

fn buildAttentionSeq(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // No positions/end_index: k/v are a plain sequence, so the kernel takes each
    // query's position to be its row and all T keys to be live. Also the path where
    // bindings 3/4 are dummies — a wrong `has_idx` would read q as i32 and diverge.
    // GQA (4 q heads over 2 kv heads), causal, T long enough for several 256-key
    // online-softmax chunks.
    const q = try makeInput(&g, mgr, &.{ 2, 300, 4, 32 }, 50);
    const k = try makeInput(&g, mgr, &.{ 2, 300, 2, 32 }, 51);
    const v = try makeInput(&g, mgr, &.{ 2, 300, 2, 24 }, 52);
    const out = try g.addAttention(q, k, v, .{}, 0.1767767, .causal, 0.0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: attention over a plain sequence (no index operands) matches CPU" {
    try expectGpuMatchesCpu(buildAttentionSeq, 2 * 300 * 4 * 24, 2e-5);
}

fn buildAttentionSeqNonCausal(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // Bidirectional (encoder-shaped) over the same sequence layout.
    const q = try makeInput(&g, mgr, &.{ 1, 24, 3, 32 }, 53);
    const k = try makeInput(&g, mgr, &.{ 1, 24, 3, 32 }, 54);
    const v = try makeInput(&g, mgr, &.{ 1, 24, 3, 32 }, 55);
    const out = try g.addAttention(q, k, v, .{}, 0.25, .full, 0.0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: attention over a plain sequence (bidirectional) matches CPU" {
    try expectGpuMatchesCpu(buildAttentionSeqNonCausal, 1 * 24 * 3 * 32, 2e-5);
}

fn buildMHACached(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // GQA decode-ish shape with a T large enough to force several 256-key
    // chunks through the online softmax (T=600, end=520 / 100 per batch).
    const q = try makeInput(&g, mgr, &.{ 2, 3, 4, 32 }, 60);
    const k = try makeInput(&g, mgr, &.{ 2, 600, 2, 32 }, 61);
    const v = try makeInput(&g, mgr, &.{ 2, 600, 2, 32 }, 62);
    const pos = try makeInputI32(&g, mgr, &.{ 2, 3 }, &.{ 517, 518, 519, 97, 98, 99 });
    const end = try makeInputI32(&g, mgr, &.{2}, &.{ 520, 100 });
    const out = try g.addAttention(q, k, v, .{ .query_positions = pos, .kv_lengths = end }, 0.1767767, .causal, 0.0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: cached GQA attention (f32 caches, multi-chunk) matches CPU" {
    try expectGpuMatchesCpu(buildMHACached, 2 * 3 * 4 * 32, 2e-5);
}

/// f16 input tensor with the same deterministic pattern as `makeInput`.
fn makeInputF16(g: *Graph, mgr: *StorageManager, shape: []const usize, seed: u32) !aion.graph.ValueId {
    const id = try mgr.createTensor(.f16, shape, .{});
    var n: usize = 1;
    for (shape) |d| n *= d;
    const data = try mgr.allocator.alloc(f16, n);
    defer mgr.allocator.free(data);
    for (data, 0..) |*val, i| {
        const p: u32 = @intCast((i * 2654435761 + seed) % 1000);
        val.* = @floatCast((@as(f32, @floatFromInt(p)) - 500.0) * 0.004);
    }
    try mgr.writeFromPackedScalar(id, std.mem.sliceAsBytes(data));
    const v = try g.addInput(.f16, shape);
    try g.bindExternal(v, id);
    return v;
}

fn buildMHACachedF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // f16 caches + sliding window + logit soft cap in one program.
    const q = try makeInput(&g, mgr, &.{ 1, 2, 2, 16 }, 63);
    const k = try makeInputF16(&g, mgr, &.{ 1, 64, 1, 16 }, 64);
    const v = try makeInputF16(&g, mgr, &.{ 1, 64, 1, 16 }, 65);
    const pos = try makeInputI32(&g, mgr, &.{ 1, 2 }, &.{ 48, 49 });
    const end = try makeInputI32(&g, mgr, &.{1}, &.{50});
    const out = try g.addAttention(q, k, v, .{ .query_positions = pos, .kv_lengths = end }, 0.25, .sliding(19, 0), 30.0);
    return finishProg(alloc, &g, mgr, out);
}

fn buildMHACachedSplitK(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // Long cache (T=2048 >= the split-K threshold) with a decode-shaped q:
    // exercises the flash-decoding split + merge path end-to-end.
    const q = try makeInput(&g, mgr, &.{ 1, 2, 4, 32 }, 66);
    const k = try makeInput(&g, mgr, &.{ 1, 2048, 2, 32 }, 67);
    const v = try makeInput(&g, mgr, &.{ 1, 2048, 2, 32 }, 68);
    const pos = try makeInputI32(&g, mgr, &.{ 1, 2 }, &.{ 1990, 1991 });
    const end = try makeInputI32(&g, mgr, &.{1}, &.{1992});
    const out = try g.addAttention(q, k, v, .{ .query_positions = pos, .kv_lengths = end }, 0.1767767, .causal, 0.0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: cached GQA attention (split-K long cache) matches CPU" {
    try expectGpuMatchesCpu(buildMHACachedSplitK, 1 * 2 * 4 * 32, 2e-5);
}

test "gpu backend: cached GQA attention (f16 caches, sliding window, soft cap) matches CPU" {
    // f16 cache rounding is identical on both sides, but the CPU soft cap uses
    // a tanh approximation while the GPU uses hardware tanh.
    try expectGpuMatchesCpu(buildMHACachedF16, 1 * 2 * 2 * 16, 5e-3);
}

// Prefill over a cache the way a decoder layer runs it: many query rows at once,
// so the block kernel takes them. Gemma-shaped: 8 heads over one kv head at 256
// dims, f16 caches, positions offset into the cache, a sliding window with a soft
// cap, and a ragged 37-row query that leaves the last block partly empty.
fn buildPrefillSliding(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const q = try makeInput(&g, mgr, &.{ 1, 37, 8, 256 }, 80);
    const k = try makeInputF16(&g, mgr, &.{ 1, 64, 1, 256 }, 81);
    const v = try makeInputF16(&g, mgr, &.{ 1, 64, 1, 256 }, 82);
    var positions: [37]i32 = undefined;
    for (&positions, 0..) |*x, i| x.* = @intCast(20 + i);
    const pos = try makeInputI32(&g, mgr, &.{ 1, 37 }, &positions);
    const end = try makeInputI32(&g, mgr, &.{1}, &.{57});
    const out = try g.addAttention(q, k, v, .{ .query_positions = pos, .kv_lengths = end }, 0.0625, .sliding(31, 0), 30.0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: prefill attention (f16 cache, sliding window, soft cap) matches CPU" {
    try expectGpuMatchesCpuWith(buildPrefillSliding, 1 * 37 * 8 * 256, 1e-4, .{ .f16_tiles = .forbid });
}

// The widest head the prefill kernels take (512, a global layer's: two value
// slices on the matrix kernel), with a group of 3 heads per kv head.
fn buildPrefillWide(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const q = try makeInput(&g, mgr, &.{ 1, 24, 6, 512 }, 83);
    const k = try makeInputF16(&g, mgr, &.{ 1, 24, 2, 512 }, 84);
    const v = try makeInputF16(&g, mgr, &.{ 1, 24, 2, 512 }, 85);
    const out = try g.addAttention(q, k, v, .{}, 0.044194, .causal, 0.0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: prefill attention (512-wide heads, 3-head groups) matches CPU" {
    try expectGpuMatchesCpuWith(buildPrefillWide, 1 * 24 * 6 * 512, 1e-4, .{ .f16_tiles = .forbid });
}

// f32 caches and 64-wide heads, scored unscaled: scores spread over tens, so a
// row's max climbs past the matrix kernel's reference several times across its
// 32-key blocks, and every move rescales what is already accumulated.
fn buildPrefillMovingMax(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const q = try makeInput(&g, mgr, &.{ 2, 104, 8, 64 }, 86);
    const k = try makeInput(&g, mgr, &.{ 2, 104, 2, 64 }, 87);
    const v = try makeInput(&g, mgr, &.{ 2, 104, 2, 64 }, 88);
    const out = try g.addAttention(q, k, v, .{}, 1.0, .causal, 0.0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: prefill attention (f32 caches, moving row max) matches CPU" {
    try expectGpuMatchesCpu(buildPrefillMovingMax, 2 * 104 * 8 * 64, 1e-4);
}

// The same prefills on f16 matrix tiles (q and the probabilities rounded to f16,
// f32 accumulation), compared as a relative error. The wide one over a cache of
// whole tiles (32 rows of 512); the moving max over f16 caches, 64 wide (one
// SIMD group), 112 rows.
fn buildPrefillWideTiles(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const q = try makeInput(&g, mgr, &.{ 1, 32, 6, 512 }, 83);
    const k = try makeInputF16(&g, mgr, &.{ 1, 32, 2, 512 }, 84);
    const v = try makeInputF16(&g, mgr, &.{ 1, 32, 2, 512 }, 85);
    const out = try g.addAttention(q, k, v, .{}, 0.044194, .causal, 0.0);
    return finishProg(alloc, &g, mgr, out);
}
fn buildPrefillMovingMaxF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const q = try makeInput(&g, mgr, &.{ 2, 112, 8, 64 }, 86);
    const k = try makeInputF16(&g, mgr, &.{ 2, 112, 2, 64 }, 87);
    const v = try makeInputF16(&g, mgr, &.{ 2, 112, 2, 64 }, 88);
    const out = try g.addAttention(q, k, v, .{}, 1.0, .causal, 0.0);
    return finishProg(alloc, &g, mgr, out);
}

/// What rounding q and the probabilities to f16 leaves of a relative error.
const ATTN_F16_MAX_NMSE: f64 = 1e-5;

test "gpu backend: prefill attention on f16 matrix tiles matches CPU" {
    const tiles: RunOpts = .{ .f16_tiles = .require, .inspect = expectAttnMx16Ran };
    try expectGpuMatchesCpuNmseWith(buildPrefillSliding, 1 * 37 * 8 * 256, ATTN_F16_MAX_NMSE, tiles);
    try expectGpuMatchesCpuNmseWith(buildPrefillWideTiles, 1 * 32 * 6 * 512, ATTN_F16_MAX_NMSE, tiles);
    try expectGpuMatchesCpuNmseWith(buildPrefillMovingMaxF16, 2 * 112 * 8 * 64, ATTN_F16_MAX_NMSE, tiles);
}

/// The attention ran on the f16 tiles, not a fallback.
fn expectAttnMx16Ran(gb: *const gpu.GpuBackend) !void {
    var it = gb.pipes.modules.keyIterator();
    while (it.next()) |name| {
        if (std.mem.startsWith(u8, name.*, "attention_mx16_")) return;
    }
    return error.TestExpectedAttnMx16;
}

// ---- conv ----

fn buildConv1D(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // Grouped + strided + padded, with bias: x [2, 20, 6], w [5, 3, 8], groups=2
    // -> out [2, 10, 8].
    const x = try makeInput(&g, mgr, &.{ 2, 20, 6 }, 70);
    const w = try makeInput(&g, mgr, &.{ 5, 3, 8 }, 71);
    const b = try makeInput(&g, mgr, &.{8}, 72);
    const out = try g.addConv1D(x, w, b, 2, 1, 2, 1, 2);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: conv1d (grouped, strided, biased) matches CPU" {
    try expectGpuMatchesCpu(buildConv1D, 2 * 10 * 8, 1e-4);
}

fn buildConv1DReflect(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // Reflect padding, dilation 2: x [1, 16, 4], w [3, 4, 4] -> out [1, 12, 4].
    const x = try makeInput(&g, mgr, &.{ 1, 16, 4 }, 73);
    const w = try makeInput(&g, mgr, &.{ 3, 4, 4 }, 74);
    const out = try g.addConv1DWithPadMode(x, w, null, 1, 2, 0, 0, .reflect, 1);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: conv1d (reflect pad, dilated, no bias) matches CPU" {
    try expectGpuMatchesCpu(buildConv1DReflect, 1 * 12 * 4, 1e-4);
}

fn buildConv1DReflectGemm(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // A batched, strided single-channel filter bank with reflect padding on both
    // sides (an STFT-style frontend): x [8, 72, 1], w [16, 1, 36], stride 8,
    // pads 4 / 8 -> out [8, 9, 36]. Big enough for the implicit-GEMM route.
    const x = try makeInput(&g, mgr, &.{ 8, 72, 1 }, 83);
    const w = try makeInput(&g, mgr, &.{ 16, 1, 36 }, 84);
    const b = try makeInput(&g, mgr, &.{36}, 85);
    const out = try g.addConv1DWithPadMode(x, w, b, 8, 1, 4, 8, .reflect, 1);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: conv1d (batched, strided, reflect both sides) matches CPU" {
    try expectGpuMatchesCpu(buildConv1DReflectGemm, 8 * 9 * 36, 1e-4);
}

fn buildConv1DDepthwise(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // Depthwise causal (Nemotron Conformer shape): groups == c_in == c_out == 8,
    // k=3, pad_left=2, pad_right=0, stride 1 -> exercises conv_dw_f32.
    const x = try makeInput(&g, mgr, &.{ 1, 12, 8 }, 78);
    const w = try makeInput(&g, mgr, &.{ 3, 1, 8 }, 79);
    const b = try makeInput(&g, mgr, &.{8}, 80);
    const out = try g.addConv1D(x, w, b, 1, 1, 2, 0, 8);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: conv1d (depthwise causal) matches CPU" {
    try expectGpuMatchesCpu(buildConv1DDepthwise, 1 * 12 * 8, 1e-4);
}

fn buildConv1DDepthwiseStride2(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // Depthwise, stride 2, batch 2, no bias: groups == c_in == c_out == 16, k=3,
    // pad_left=1 -> out [2, 10, 16]. Exercises the stride-2 span + x_base offset.
    const x = try makeInput(&g, mgr, &.{ 2, 20, 16 }, 81);
    const w = try makeInput(&g, mgr, &.{ 3, 1, 16 }, 82);
    const out = try g.addConv1D(x, w, null, 2, 1, 1, 0, 16);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: conv1d (depthwise stride 2, batched) matches CPU" {
    try expectGpuMatchesCpu(buildConv1DDepthwiseStride2, 2 * 10 * 16, 1e-4);
}

fn buildConv2D(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // Asymmetric strides/dilations/pads with bias:
    // x [1, 10, 12, 3], w [3, 3, 3, 5] -> out [1, 5, 10, 5].
    const x = try makeInput(&g, mgr, &.{ 1, 10, 12, 3 }, 75);
    const w = try makeInput(&g, mgr, &.{ 3, 3, 3, 5 }, 76);
    const b = try makeInput(&g, mgr, &.{5}, 77);
    const out = try g.addConv2D(x, w, b, 2, 1, 1, 2, 1, 1, 2, 0, 1);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: conv2d matches CPU" {
    try expectGpuMatchesCpu(buildConv2D, 1 * 5 * 10 * 5, 1e-4);
}

// The implicit-GEMM path is only chosen when the output is at least one block
// wide (bn >= 64), so the small conv above never reaches it. These do.

// VGG's interior shape: 3x3 stride 1 pad 1, both channel counts vec4-aligned.
fn buildConv2DGemm(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInput(&g, mgr, &.{ 1, 9, 7, 64 }, 91);
    const w = try makeInput(&g, mgr, &.{ 3, 3, 64, 64 }, 92);
    const b = try makeInput(&g, mgr, &.{64}, 93);
    const out = try g.addConv2D(x, w, b, 1, 1, 1, 1, 1, 1, 1, 1, 1);
    return finishProg(alloc, &g, mgr, out);
}
test "gpu backend: conv2d implicit GEMM matches CPU" {
    try expectGpuMatchesCpu(buildConv2DGemm, 1 * 9 * 7 * 64, 1e-4);
}

// VGG's first layer: c_in = 3, so every vec4 of K straddles a kernel tap and
// the gather takes its per-element path.
fn buildConv2DGemmRgb(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInput(&g, mgr, &.{ 1, 8, 8, 3 }, 94);
    const w = try makeInput(&g, mgr, &.{ 3, 3, 3, 64 }, 95);
    const out = try g.addConv2D(x, w, null, 1, 1, 1, 1, 1, 1, 1, 1, 1);
    return finishProg(alloc, &g, mgr, out);
}
test "gpu backend: conv2d implicit GEMM with unaligned channels matches CPU" {
    try expectGpuMatchesCpu(buildConv2DGemmRgb, 1 * 8 * 8 * 64, 1e-4);
}

// Asymmetric stride/dilation/pad, and an M that is not a multiple of any block,
// so the edge guards in both the gather and the store are exercised.
fn buildConv2DGemmStrided(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInput(&g, mgr, &.{ 1, 11, 13, 8 }, 96);
    const w = try makeInput(&g, mgr, &.{ 3, 2, 8, 96 }, 97);
    const b = try makeInput(&g, mgr, &.{96}, 98);
    const out = try g.addConv2D(x, w, b, 2, 1, 1, 2, 1, 1, 2, 0, 1);
    return finishProg(alloc, &g, mgr, out);
}
test "gpu backend: conv2d implicit GEMM strided and dilated matches CPU" {
    try expectGpuMatchesCpu(buildConv2DGemmStrided, 1 * 6 * 13 * 96, 1e-4);
}

// Oblong feature maps: the implicit GEMM's M runs over H*W, so a tall and a wide
// map index the input differently even at the same pixel count.
fn buildConv2DGemmTall(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInput(&g, mgr, &.{ 1, 100, 32, 64 }, 101);
    const w = try makeInput(&g, mgr, &.{ 3, 3, 64, 64 }, 102);
    const out = try g.addConv2D(x, w, null, 1, 1, 1, 1, 1, 1, 1, 1, 1);
    return finishProg(alloc, &g, mgr, out);
}
test "gpu backend: conv2d implicit GEMM over a tall output matches CPU" {
    try expectGpuMatchesCpu(buildConv2DGemmTall, 1 * 100 * 32 * 64, 1e-4);
}

fn buildConv2DGemmWide(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInput(&g, mgr, &.{ 1, 32, 100, 64 }, 103);
    const w = try makeInput(&g, mgr, &.{ 3, 3, 64, 64 }, 104);
    const out = try g.addConv2D(x, w, null, 1, 1, 1, 1, 1, 1, 1, 1, 1);
    return finishProg(alloc, &g, mgr, out);
}
test "gpu backend: conv2d implicit GEMM over a wide output matches CPU" {
    try expectGpuMatchesCpu(buildConv2DGemmWide, 1 * 32 * 100 * 64, 1e-4);
}

// Two images, no padding, an output row of 14 (so each row's second tile slides
// back) and 40 output channels (so does the second block of columns).
fn buildConv2DTilesUnpadded(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInput(&g, mgr, &.{ 2, 12, 16, 16 }, 105);
    const w = try makeInput(&g, mgr, &.{ 3, 3, 16, 40 }, 106);
    const b = try makeInput(&g, mgr, &.{40}, 107);
    const out = try g.addConv2D(x, w, b, 1, 1, 1, 1, 0, 0, 0, 0, 1);
    return finishProg(alloc, &g, mgr, out);
}
fn buildConv2DTilesPointwise(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInput(&g, mgr, &.{ 1, 16, 16, 32 }, 108);
    const w = try makeInput(&g, mgr, &.{ 1, 1, 32, 64 }, 109);
    const out = try g.addConv2D(x, w, null, 1, 1, 1, 1, 0, 0, 0, 0, 1);
    return finishProg(alloc, &g, mgr, out);
}
// Five convs of five shapes, so each is timed where it stands in the program.
fn buildConvChain(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const channels = [_]usize{ 16, 24, 32, 40, 48, 56 };
    var x = try makeInput(&g, mgr, &.{ 1, 16, 16, channels[0] }, 300);
    for (channels[0 .. channels.len - 1], channels[1..], 0..) |c_in, c_out, i| {
        const w = try makeInput(&g, mgr, &.{ 3, 3, c_in, c_out }, @intCast(301 + i));
        x = try g.addRelu(try g.addConv2D(x, w, null, 1, 1, 1, 1, 1, 1, 1, 1, 1));
    }
    return finishProg(alloc, &g, mgr, x);
}
// A kernel is timed by running it on the step's real output, ahead of whatever
// the program has recorded and not yet submitted. That output's memory may be
// shared with an earlier tensor one of those steps still reads, so the first
// run — the one that tunes — has to match wherever the program is split.
test "gpu backend: the run that tunes a kernel matches CPU wherever the program is split" {
    for ([_]usize{ 2, 3, 4, 5, 32 }) |steps| {
        try expectGpuMatchesCpuNmseWith(buildConvChain, 16 * 16 * 56, 1e-9, .{ .submit_chunk = steps });
    }
}

/// A conv without a GEMM config runs on the direct kernel, which would pass a
/// matrix-tile test unseen.
fn expectConvTuned(gb: *const gpu.GpuBackend) !void {
    try std.testing.expectEqual(@as(usize, 1), gb.tune.count(.conv));
}
// Matrix tiles read the activation in place: from a zero-padded copy where a
// window would leave it (the first three), from the tensor itself otherwise.
test "gpu backend: conv2d on matrix tiles matches CPU" {
    const tiles: RunOpts = .{ .matrix_tiles = true, .inspect = expectConvTuned };
    try expectGpuMatchesCpuWith(buildConv2DGemmTall, 1 * 100 * 32 * 64, 1e-4, tiles);
    try expectGpuMatchesCpuWith(buildConv2DGemmWide, 1 * 32 * 100 * 64, 1e-4, tiles);
    try expectGpuMatchesCpuWith(buildConv2DGemmStrided, 1 * 6 * 13 * 96, 1e-4, tiles);
    try expectGpuMatchesCpuWith(buildConv2DTilesUnpadded, 2 * 10 * 14 * 40, 1e-4, tiles);
    try expectGpuMatchesCpuWith(buildConv2DTilesPointwise, 1 * 16 * 16 * 64, 1e-4, tiles);
}

fn buildArgMax(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // Wide rows (> one 256-thread sweep) exercise the strided scan + tie-break.
    const x = try makeInput(&g, mgr, &.{ 6, 700 }, 80);
    const out = try g.addArgMax(x, -1);
    return finishProg(alloc, &g, mgr, out);
}

// RNNT joint shape: one row of 1025 (vocab+blank). Exercises argmax over an odd
// wide row where the winner can be the LAST index (the blank) — the decode's
// emit-vs-blank decision. `spike_at` (< 0 = none) forces a clear max there.
fn buildArgMax1025(alloc: std.mem.Allocator, mgr: *StorageManager, spike_at: i64) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const n: usize = 1025;
    const id = try mgr.createTensor(.f32, &.{ 1, n }, .{});
    const data = try mgr.allocator.alloc(f32, n);
    defer mgr.allocator.free(data);
    for (data, 0..) |*v, i| {
        const k: u32 = @intCast((i * 2654435761 + 88) % 1000);
        v.* = (@as(f32, @floatFromInt(k)) - 500.0) * 0.004;
    }
    if (spike_at >= 0) data[@intCast(spike_at)] = 99.0;
    try mgr.writeFromPackedScalar(id, std.mem.sliceAsBytes(data));
    const x = try g.addInput(.f32, &.{ 1, n });
    try g.bindExternal(x, id);
    const out = try g.addArgMax(x, -1);
    return finishProg(alloc, &g, mgr, out);
}
fn buildArgMax1025Plain(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildArgMax1025(alloc, mgr, -1);
}
fn buildArgMax1025Blank(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildArgMax1025(alloc, mgr, 1024); // max at the last (blank) index
}
test "gpu backend: argmax [1,1025] matches CPU" {
    try expectGpuMatchesCpuI32(buildArgMax1025Plain, 1);
}
test "gpu backend: argmax [1,1025] winner at last index matches CPU" {
    try expectGpuMatchesCpuI32(buildArgMax1025Blank, 1);
}

test "gpu backend: argmax (last axis) matches CPU" {
    // i32 outputs are compared as raw bits (identical or fail).
    try expectGpuMatchesCpu(buildArgMax, 6, 0.0);
}

fn buildArgMaxWide(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // The deterministic pattern repeats, so equal maxima occur in different
    // column segments and exercise the global lowest-index tie break.
    const x = try makeInput(&g, mgr, &.{ 5, 8203 }, 223);
    return finishProg(alloc, &g, mgr, try g.addArgMax(x, -1));
}

test "gpu backend: argmax over wide rows matches CPU" {
    try expectGpuMatchesCpuI32(buildArgMaxWide, 5);
}

fn buildArgMaxVectorWide(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInput(&g, mgr, &.{8203}, 225);
    return finishProg(alloc, &g, mgr, try g.addArgMax(x, -1));
}

test "gpu backend: argmax over a long vector matches CPU" {
    try expectGpuMatchesCpuI32(buildArgMaxVectorWide, 1);
}

fn buildScatter(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const buf = try makeInput(&g, mgr, &.{ 8, 16 }, 81);
    const idx = try makeInputI32(&g, mgr, &.{1}, &.{5});
    const src = try makeInput(&g, mgr, &.{16}, 82);
    const out = try g.addScatter(buf, idx, src, 0, 0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: row scatter matches CPU" {
    try expectGpuMatchesCpu(buildScatter, 8 * 16, 0.0);
}

// Same word-copy argument as the gathers: the scatter kernel never interprets
// the bits it moves, so a 2-byte dtype only halves the words per row.
fn buildScatterF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const buf = try g.addCast(try makeInput(&g, mgr, &.{ 8, 16 }, 81), .f16);
    const idx = try makeInputI32(&g, mgr, &.{1}, &.{5});
    const src = try g.addCast(try makeInput(&g, mgr, &.{16}, 82), .f16);
    const out = try g.addCast(try g.addScatter(buf, idx, src, 0, 0), .f32);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: row scatter (f16, device word copy) matches CPU" {
    try expectGpuMatchesCpu(buildScatterF16, 8 * 16, 1e-6);
}

// A destination past the binding limit: the [64, 16] f32 buffer is 4 KiB, and under a
// 3 KiB limit it is two 32-row chunks. The row lands in the second, so each chunk is
// dispatched with its row range and the first no-ops.
fn buildScatterChunked(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const buf = try makeInput(&g, mgr, &.{ 64, 16 }, 81);
    const idx = try makeInputI32(&g, mgr, &.{1}, &.{40});
    const src = try makeInput(&g, mgr, &.{16}, 82);
    const out = try g.addScatter(buf, idx, src, 0, 0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: row scatter into a chunked buffer matches CPU" {
    try expectGpuMatchesCpuChunked(buildScatterChunked, 64 * 16, 0.0, 3 << 10);
}

/// Three slices of `shape` along `axis`, or three per batch, written over. The picks
/// are distinct: which of two writes to one place wins is unspecified.
fn buildScatterNd(comptime shape: []const usize, comptime idx_shape: []const usize, comptime updates: []const usize, comptime axis: i32, comptime batch_dims: usize, comptime dtype: aion.types.DType) fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg {
    return struct {
        fn build(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
            var g = Graph.init(alloc);
            defer g.deinit();
            const data = try g.addCast(try makeInput(&g, mgr, shape, 83), dtype);
            const idx = try makeInputI32(&g, mgr, idx_shape, (&[_]i32{ 3, -1, 1, 1, 0, -1 })[0..if (batch_dims == 0) 3 else 6]);
            const upd = try g.addCast(try makeInput(&g, mgr, updates, 84), dtype);
            return finishProg(alloc, &g, mgr, try g.addCast(try g.addScatter(data, idx, upd, axis, batch_dims), .f32));
        }
    }.build;
}

test "gpu backend: general scatter matches CPU" {
    inline for (.{ .f32, .f16, .i32 }) |dtype| {
        try expectGpuMatchesCpu(buildScatterNd(&.{7}, &.{3}, &.{3}, 0, 0, dtype), 7, 0.0);
        try expectGpuMatchesCpu(buildScatterNd(&.{ 6, 5 }, &.{3}, &.{ 3, 5 }, 0, 0, dtype), 6 * 5, 0.0);
        try expectGpuMatchesCpu(buildScatterNd(&.{ 2, 7, 5 }, &.{3}, &.{ 2, 3, 5 }, 1, 0, dtype), 2 * 7 * 5, 0.0);
        try expectGpuMatchesCpu(buildScatterNd(&.{ 2, 7, 5 }, &.{ 2, 3 }, &.{ 2, 3, 5 }, 1, 1, dtype), 2 * 7 * 5, 0.0);
        try expectGpuMatchesCpu(buildScatterNd(&.{ 2, 7 }, &.{ 2, 3 }, &.{ 2, 3 }, 1, 1, dtype), 2 * 7, 0.0);
    }
}

// Rows either side of a chunk boundary, along with elements inside the rows.
fn buildScatterAcrossChunks(comptime axis: i32) fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg {
    return struct {
        fn build(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
            var g = Graph.init(alloc);
            defer g.deinit();
            const data = try makeInput(&g, mgr, &.{ 64, 16 }, 85);
            const idx = try makeInputI32(&g, mgr, &.{3}, if (axis == 0) &.{ 63, 31, 32 } else &.{ 3, 15, 0 });
            const upd = try makeInput(&g, mgr, if (axis == 0) &.{ 3, 16 } else &.{ 64, 3 }, 86);
            return finishProg(alloc, &g, mgr, try g.addScatter(data, idx, upd, axis, 0));
        }
    }.build;
}

test "gpu backend: general scatter into a chunked buffer matches CPU" {
    try expectGpuMatchesCpuChunked(buildScatterAcrossChunks(0), 64 * 16, 0.0, 3 << 10);
    try expectGpuMatchesCpuChunked(buildScatterAcrossChunks(1), 64 * 16, 0.0, 3 << 10);
}

// Regression guard: the scatter destination index is COMPUTED ON DEVICE (the
// decode-loop emit case). The device scatter kernel reads it on-GPU, so the row
// must land at the freshly computed index, not a stale one.
fn buildScatterDeviceIdx(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const buf = try makeInput(&g, mgr, &.{ 8, 16 }, 81);
    const base = try makeInputI32(&g, mgr, &.{1}, &.{5});
    const zero = try makeInputI32(&g, mgr, &.{1}, &.{0});
    const idx = try g.addElemwiseBinary(.add, base, zero); // device-computed index
    const src = try makeInput(&g, mgr, &.{16}, 82);
    const out = try g.addScatter(buf, idx, src, 0, 0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: row scatter with device-computed index matches CPU" {
    try expectGpuMatchesCpu(buildScatterDeviceIdx, 8 * 16, 0.0);
}

// ---- fft / stft / rel-pos mha ------------------------------------------

fn buildRFFT(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInput(&g, mgr, &.{ 3, 64 }, 100);
    const out = try g.addRFFT(x);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: rfft matches CPU" {
    // CPU runs an O(n log n) FFT plan, GPU a direct DFT — same math, different
    // rounding order.
    try expectGpuMatchesCpu(buildRFFT, 3 * 66, 1e-3);
}

fn buildSTFT(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // batch=2, samples=256, n_fft=64, hop=32, center -> [2, 9, 66].
    const signal = try makeInput(&g, mgr, &.{ 2, 256 }, 101);
    const window = try makeInput(&g, mgr, &.{64}, 102);
    const out = try g.addSTFT(signal, window, 64, 32, true);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: stft (centered) matches CPU" {
    try expectGpuMatchesCpu(buildSTFT, 2 * 9 * 66, 1e-3);
}

fn buildSTFTAudio(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // ASR front-end shape: 1s of 16 kHz audio, n_fft=512, hop=160 -> [1, 101, 514].
    const signal = try makeInput(&g, mgr, &.{ 1, 16000 }, 110);
    const window = try makeInput(&g, mgr, &.{512}, 111);
    const out = try g.addSTFT(signal, window, 512, 160, true);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: stft (asr-scale, hop not dividing n_fft) matches CPU" {
    try expectGpuMatchesCpu(buildSTFTAudio, 1 * 101 * 514, 2e-3);
}

/// Conformer self-attention, `((q + u)·k_j + (q + v)·pe[zero + j - i]) * scale`
/// plus `mask`, as models build it: the position term one matmul against the
/// `[H, D, P]` table, given to `Attention` as its `rel` input.
fn relPosAttention(g: *Graph, q: aion.graph.ValueId, k: aion.graph.ValueId, v: aion.graph.ValueId, pe: aion.graph.ValueId, u: aion.graph.ValueId, vb: aion.graph.ValueId, mask: ?aion.graph.ValueId, scale: f32, window: aion.graph.AttentionWindow, zero: usize, cap: f32) !aion.graph.ValueId {
    const q_u = try g.addElemwiseBinary(.add, q, u);
    const q_v = try g.addElemwiseBinary(.add, q, vb);
    const rel = try g.addMatMul(try g.addViewPermute(q_v, &.{ 0, 2, 1, 3 }), pe, 1.0, 0.0);
    const bias: ?aion.graph.ValueId = if (mask) |m| blk: {
        const ms = g.values.items[@intCast(m)].shape;
        break :blk try g.addViewReshape(m, &.{ 1, 1, ms[0], ms[1] });
    } else null;
    return g.addAttention(q_u, k, v, .{ .rel = rel, .rel_zero_index = zero, .bias = bias }, scale, window, cap);
}

fn buildRelPosMasked(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // [B, T, H, D] = [2, 10, 2, 16]; pe [H, D, 2T - 1]; an additive [T, T] mask.
    const q = try makeInput(&g, mgr, &.{ 2, 10, 2, 16 }, 103);
    const k = try makeInput(&g, mgr, &.{ 2, 10, 2, 16 }, 104);
    const v = try makeInput(&g, mgr, &.{ 2, 10, 2, 16 }, 105);
    const pe = try makeInput(&g, mgr, &.{ 2, 16, 19 }, 106);
    const u = try makeInput(&g, mgr, &.{ 2, 16 }, 107);
    const vb = try makeInput(&g, mgr, &.{ 2, 16 }, 108);
    const mask = try makeInput(&g, mgr, &.{ 10, 10 }, 109);
    return finishProg(alloc, &g, mgr, try relPosAttention(&g, q, k, v, pe, u, vb, mask, 0.25, .full, 9, 0));
}

test "gpu backend: rel-pos attention (masked) matches CPU" {
    try expectGpuMatchesCpu(buildRelPosMasked, 2 * 10 * 2 * 16, 2e-3);
}

/// One window vocabulary, two kernels: sweep every shape through both so the GPU's
/// interval arithmetic and block skipping cannot drift from the CPU's.
const window_cases = .{
    aion.graph.AttentionWindow.causal,
    aion.graph.AttentionWindow.full,
    aion.graph.AttentionWindow.sliding(7, 0),
    aion.graph.AttentionWindow.sliding(3, 3),
    aion.graph.AttentionWindow.sliding(0, 0),
    aion.graph.AttentionWindow.sliding(5, aion.graph.AttentionWindow.unbounded),
    aion.graph.AttentionWindow.chunked(8, 4),
    aion.graph.AttentionWindow.chunked(8, 0),
    aion.graph.AttentionWindow.chunked(3, 7),
};

fn windowedAttention(comptime w: aion.graph.AttentionWindow) fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg {
    return struct {
        fn build(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
            var g = Graph.init(alloc);
            defer g.deinit();
            const q = try makeInput(&g, mgr, &.{ 1, 40, 4, 32 }, 70);
            const k = try makeInput(&g, mgr, &.{ 1, 40, 2, 32 }, 71);
            const v = try makeInput(&g, mgr, &.{ 1, 40, 2, 24 }, 72);
            const out = try g.addAttention(q, k, v, .{}, 0.1767767, w, 0.0);
            return finishProg(alloc, &g, mgr, out);
        }
    }.build;
}

test "gpu backend: every attention window shape matches CPU" {
    inline for (window_cases) |w| {
        try expectGpuMatchesCpu(windowedAttention(w), 1 * 40 * 4 * 24, 2e-5);
    }
}

// A table of 13 offsets narrower than most windows, so its edges add nothing, and
// Gemma's soft cap.
fn windowedRelPos(comptime w: aion.graph.AttentionWindow) fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg {
    return struct {
        fn build(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
            var g = Graph.init(alloc);
            defer g.deinit();
            const q = try makeInput(&g, mgr, &.{ 2, 20, 2, 16 }, 113);
            const k = try makeInput(&g, mgr, &.{ 2, 20, 2, 16 }, 114);
            const v = try makeInput(&g, mgr, &.{ 2, 20, 2, 16 }, 115);
            const pe = try makeInput(&g, mgr, &.{ 2, 16, 13 }, 116);
            const u = try makeInput(&g, mgr, &.{ 2, 16 }, 117);
            const vb = try makeInput(&g, mgr, &.{ 2, 16 }, 118);
            return finishProg(alloc, &g, mgr, try relPosAttention(&g, q, k, v, pe, u, vb, null, 0.25, w, 6, 50.0));
        }
    }.build;
}

test "gpu backend: every rel-pos window shape matches CPU" {
    inline for (window_cases) |w| {
        try expectGpuMatchesCpu(windowedRelPos(w), 2 * 20 * 2 * 16, 2e-3);
    }
}

/// `tq` queries over the last of `t` keys, with `rel` and a `bias` that is per batch
/// and head or broadcast, through whichever kernel the shape selects: row (few
/// queries), split-K (few queries over many keys), block (f32, d 16), and the f32
/// and f16 matrix tiles (d 64, f16 caches for the latter).
fn relAndBias(comptime tq: usize, comptime t: usize, comptime d: usize, comptime kv_f16: bool, comptime full_bias: bool) fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg {
    return struct {
        fn build(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
            var g = Graph.init(alloc);
            defer g.deinit();
            const q = try makeInput(&g, mgr, &.{ 2, tq, 4, d }, 130);
            var k = try makeInput(&g, mgr, &.{ 2, t, 2, d }, 131);
            var v = try makeInput(&g, mgr, &.{ 2, t, 2, d }, 132);
            if (kv_f16) {
                k = try g.addCast(k, .f16);
                v = try g.addCast(v, .f16);
            }
            const rel = try makeInput(&g, mgr, &.{ 2, 4, tq, 9 }, 133);
            const bias = try makeInput(&g, mgr, if (full_bias) &.{ 2, 4, tq, t } else &.{ 1, 1, tq, t }, 134);
            // Long enough to split only when the window spans the keys.
            const window: aion.graph.AttentionWindow = if (t > 256) .causal else .sliding(11, 2);
            const out = try g.addAttention(q, k, v, .{ .rel = rel, .rel_zero_index = 6, .bias = bias }, 0.2, window, 30.0);
            return finishProg(alloc, &g, mgr, out);
        }
    }.build;
}

test "gpu backend: attention rel and bias terms match CPU on every kernel" {
    try expectGpuMatchesCpu(relAndBias(2, 40, 16, false, true), 2 * 2 * 4 * 16, 2e-4);
    try expectGpuMatchesCpu(relAndBias(1, 640, 16, false, false), 2 * 1 * 4 * 16, 2e-4);
    try expectGpuMatchesCpu(relAndBias(20, 40, 16, false, true), 2 * 20 * 4 * 16, 2e-4);
    try expectGpuMatchesCpu(relAndBias(16, 48, 64, false, false), 2 * 16 * 4 * 64, 2e-3);
    try expectGpuMatchesCpu(relAndBias(16, 48, 64, true, true), 2 * 16 * 4 * 64, 2e-2);
}

// ---- concat / views -------------------------------------------------------------

fn buildConcat(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // Three inputs on the inner axis (outer=4): [4,4] ++ [4,8] ++ [4,4] -> [4,16].
    const a = try makeInput(&g, mgr, &.{ 4, 4 }, 120);
    const b = try makeInput(&g, mgr, &.{ 4, 8 }, 121);
    const cc = try makeInput(&g, mgr, &.{ 4, 4 }, 122);
    const out = try g.addConcat(&.{ a, b, cc }, 1);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: concat (inner axis, 3 inputs) matches CPU" {
    try expectGpuMatchesCpu(buildConcat, 4 * 16, 0.0);
}

// Every row and two of the three input boundaries are odd in f16 elements.
// Adjacent inputs therefore share destination u32 words; the u16 concat kernel
// must preserve the other lane while filling its own segment.
fn buildConcatF16OddBoundaries(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const a = try makeInputF16(&g, mgr, &.{ 4, 3 }, 126);
    const b = try makeInputF16(&g, mgr, &.{ 4, 4 }, 127);
    const cc = try makeInputF16(&g, mgr, &.{ 4, 2 }, 128);
    const out = try g.addConcat(&.{ a, b, cc }, 1); // [4, 9]
    return finishProg(alloc, &g, mgr, try g.addCast(out, .f32));
}

test "gpu backend: concat (f16, odd boundaries) matches CPU" {
    try expectGpuMatchesCpu(buildConcatF16OddBoundaries, 4 * 9, 1e-6);
}

fn buildViewChain(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // unsqueeze -> squeeze -> reshape -> permute -> slice: covers the
    // ReshapeScalar and View exec paths.
    const x = try makeInput(&g, mgr, &.{ 6, 8 }, 123);
    const un = try g.addViewUnsqueeze(x, 0); // [1, 6, 8]
    const sq = try g.addViewSqueeze(un, 0); // [6, 8]
    const rs = try g.addViewReshape(sq, &.{ 4, 12 });
    const tr = try g.addViewPermute(rs, &.{ 1, 0 }); // [12, 4]
    const sl = try g.addViewSliceND(tr, &.{ 2, 1 }, &.{ 8, 2 }); // [8, 2]
    return finishProg(alloc, &g, mgr, sl);
}

test "gpu backend: view chain (reshape/permute/slice) matches CPU" {
    try expectGpuMatchesCpu(buildViewChain, 8 * 2, 0.0);
}

// f16 transpose takes a distinct kernel: a word view cannot express an
// element-granularity permutation, so one thread builds each destination word
// from two source elements. Transposing twice must return the original.
fn buildTransposeF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try g.addCast(try makeInput(&g, mgr, &.{ 6, 8 }, 124), .f16);
    const tr = try g.addViewPermute(x, &.{ 1, 0 }); // [8, 6]
    const back = try g.addViewPermute(tr, &.{ 1, 0 }); // [6, 8]
    return finishProg(alloc, &g, mgr, try g.addCast(back, .f32));
}

// `enable f16;` with 2-byte `array<f16>` addressing must compile: device creation
// requires the feature, and the f16 view kernels are written against it.
test "gpu backend: shader-f16 storage compiles" {
    var device = try testGpu();
    defer device.deinit();
    var gb = gpu.GpuBackend.init(std.testing.allocator, &device);
    defer gb.deinit();
    const src =
        \\enable f16;
        \\@group(0) @binding(0) var<storage, read> x: array<f16>;
        \\@group(0) @binding(1) var<storage, read_write> o: array<f16>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(global_invocation_id) g: vec3<u32>) {
        \\    o[g.x] = x[g.x] + f16(1.0);
        \\}
    ;
    _ = try gb.pipes.get(.{ .name = "f16probe", .wgsl = src }, "main");
}

test "gpu backend: a matrix transposed (f16) matches CPU" {
    try expectGpuMatchesCpu(buildTransposeF16, 6 * 8, 1e-6);
}

// Odd dst row length: destination words straddle rows, so the word-per-row kernel
// gives way to the per-lane gather.
fn buildTransposeF16Odd(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInputF16(&g, mgr, &.{ 7, 5 }, 96);
    const tr = try g.addViewPermute(x, &.{ 1, 0 }); // [5, 7]
    return finishProg(alloc, &g, mgr, try g.addCast(tr, .f32));
}

test "gpu backend: a matrix transposed (f16, odd rows) matches CPU" {
    try expectGpuMatchesCpu(buildTransposeF16Odd, 5 * 7, 1e-6);
}

// A reshape that regroups whole trailing dims and back: one buffer copy each way.
// Both backends run the identical program, so the result must be byte-exact.
fn buildReshapeRegroup(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInput(&g, mgr, &.{ 4, 6, 8 }, 77);
    const rs = try g.addViewReshape(x, &.{ 4, 48 }); // regroup whole trailing dims
    const back = try g.addViewReshape(rs, &.{ 4, 6, 8 });
    const y = try g.addElemwiseBinary(.add, back, x);
    return finishProg(alloc, &g, mgr, y);
}

test "gpu backend: reshape regrouping trailing dims matches CPU" {
    try expectGpuMatchesCpu(buildReshapeRegroup, 4 * 6 * 8, 0.0);
}

// Slice along dim 1 (the "time" axis) of a [B, T, H, D] tensor, the streaming
// attention-cache "keep last N frames" update.
fn buildSliceNonSplitDim(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInput(&g, mgr, &.{ 1, 6, 4, 8 }, 88);
    const sl = try g.addViewSliceND(x, &.{ 0, 2, 0, 0 }, &.{ 1, 4, 4, 8 }); // slice dim 1: [2,6)
    return finishProg(alloc, &g, mgr, sl);
}

// An f16 slice with an even innermost axis: takes the word view of that
// axis (the f32 machinery with half the columns). Here the slice is on dim 1, so
// the innermost axis is untouched and whole.
fn buildSliceF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try g.addCast(try makeInput(&g, mgr, &.{ 1, 6, 4, 8 }, 88), .f16);
    const sl = try g.addViewSliceND(x, &.{ 0, 2, 0, 0 }, &.{ 1, 4, 4, 8 });
    return finishProg(alloc, &g, mgr, try g.addCast(sl, .f32));
}

test "gpu backend: slice (f16) matches CPU" {
    try expectGpuMatchesCpu(buildSliceF16, 1 * 4 * 4 * 8, 1e-6);
}

// An f16 slice with an odd source row width, an odd start, and an
// odd extent — no word view of the innermost axis exists, so this route must
// take the element-addressed gather too. The CPU slice is byte-addressed and
// accepts these shapes, so a refusal here would be a GPU-only hole.
fn buildSliceF16Odd(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInputF16(&g, mgr, &.{ 3, 65 }, 95);
    const sl = try g.addViewSliceND(x, &.{ 1, 3 }, &.{ 2, 5 });
    var built = try finishProg(alloc, &g, mgr, try g.addCast(sl, .f32));
    errdefer built.prog.deinit();
    return built;
}

test "gpu backend: slice (f16, odd boundaries) matches CPU" {
    try expectGpuMatchesCpu(buildSliceF16Odd, 2 * 5, 1e-6);
}

test "gpu backend: slice along an inner dim matches CPU" {
    try expectGpuMatchesCpu(buildSliceNonSplitDim, 1 * 4 * 4 * 8, 0.0);
}

// The second half of a [1, 2H] row (H=640), a slice at a large offset.
fn buildSliceSecondHalf(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInput(&g, mgr, &.{ 1, 1280 }, 30);
    const out = try g.addViewSliceND(x, &.{ 0, 640 }, &.{ 1, 640 });
    return finishProg(alloc, &g, mgr, out);
}
test "gpu backend: slice second half [1,1280]->[1,640] matches CPU" {
    try expectGpuMatchesCpu(buildSliceSecondHalf, 640, 0.0);
}

// The RNNT decoder's state gate multiplies a per-hidden delta [H,1] by the scalar
// emit flag [1] (ordinary scalar broadcasting).
fn buildBcastMulColVec(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const a = try makeInput(&g, mgr, &.{ 640, 1 }, 31);
    const b = try makeInput(&g, mgr, &.{1}, 32);
    const out = try g.addElemwiseBinary(.mul, a, b);
    return finishProg(alloc, &g, mgr, out);
}
test "gpu backend: scalar multiply [640,1]x[1] matches CPU" {
    try expectGpuMatchesCpu(buildBcastMulColVec, 640, 1e-5);
}

// ---- i32 elementwise / cast -------------------------------------------------------

/// i32 input with a deterministic pattern in [-500, 500), including zeros
/// (every 9th element) so div-by-zero handling is exercised.
fn makeInputI32Pattern(g: *Graph, mgr: *StorageManager, shape: []const usize, seed: u32) !aion.graph.ValueId {
    const id = try mgr.createTensor(.i32, shape, .{});
    var n: usize = 1;
    for (shape) |d| n *= d;
    const data = try mgr.allocator.alloc(i32, n);
    defer mgr.allocator.free(data);
    for (data, 0..) |*v, i| {
        const k: u32 = @intCast((i * 2654435761 + seed) % 1000);
        v.* = if (i % 9 == 0) 0 else @as(i32, @intCast(k)) - 500;
    }
    try mgr.writeFromPackedScalar(id, std.mem.sliceAsBytes(data));
    const v = try g.addInput(.i32, shape);
    try g.bindExternal(v, id);
    return v;
}

fn buildI32Arith(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const a = try makeInput32x2(&g, mgr, 140);
    const b = try makeInput32x2(&g, mgr, 141);
    const cc = try makeInput32x2(&g, mgr, 142); // contains zeros -> div yields 0 there
    const sum = try g.addElemwiseBinary(.add, a, b);
    const prod = try g.addElemwiseBinary(.mul, sum, b);
    const diff = try g.addElemwiseBinary(.sub, prod, a);
    const quot = try g.addElemwiseBinary(.div, diff, cc);
    return finishProg(alloc, &g, mgr, quot);
}

fn makeInput32x2(g: *Graph, mgr: *StorageManager, seed: u32) !aion.graph.ValueId {
    return makeInputI32Pattern(g, mgr, &.{ 8, 32 }, seed);
}

test "gpu backend: i32 elementwise arithmetic (incl. div-by-zero) matches CPU" {
    try expectGpuMatchesCpuI32(buildI32Arith, 8 * 32);
}

fn buildI32Compare(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const a = try makeInput32x2(&g, mgr, 143);
    const b = try makeInput32x2(&g, mgr, 144);
    const lt = try g.addElemwiseBinary(.lt, a, b);
    const le = try g.addElemwiseBinary(.le, a, b);
    const gt = try g.addElemwiseBinary(.gt, a, b);
    const ge = try g.addElemwiseBinary(.ge, a, b);
    const ne = try g.addElemwiseBinary(.ne, lt, gt);
    const both = try g.addElemwiseBinary(.mul, le, ge); // 1 iff a == b
    const eq = try g.addElemwiseBinary(.eq, ne, both);
    return finishProg(alloc, &g, mgr, eq);
}

test "gpu backend: i32 comparisons match CPU" {
    try expectGpuMatchesCpu(buildI32Compare, 8 * 32, 0.0);
}

fn buildCastI32Roundtrip(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInput(&g, mgr, &.{ 8, 32 }, 145);
    const as_i32 = try g.addCast(x, .i32); // truncates
    const back = try g.addCast(as_i32, .f32);
    return finishProg(alloc, &g, mgr, back);
}

test "gpu backend: cast f32->i32->f32 (truncating) matches CPU" {
    try expectGpuMatchesCpu(buildCastI32Roundtrip, 8 * 32, 0.0);
}

// ---- control flow: If / Loop -----------------------------------------------------

fn makeInputF32(g: *Graph, mgr: *StorageManager, shape: []const usize, vals: []const f32) !aion.graph.ValueId {
    const id = try mgr.createTensor(.f32, shape, .{});
    try mgr.writeFromPackedScalar(id, std.mem.sliceAsBytes(vals));
    const v = try g.addInput(.f32, shape);
    try g.bindExternal(v, id);
    return v;
}

/// If with a device-computed predicate: argmax over a 2-vector yields the i32
/// cond (1 -> then, 0 -> else), exercising the submit/flush split + host read
/// of a GPU-produced scalar. Branch bodies do real compute (add vs mul).
fn buildIfCommon(alloc: std.mem.Allocator, mgr: *StorageManager, comptime take_then: bool) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const a = try makeInput(&g, mgr, &.{ 4, 8 }, 130);
    const b = try makeInput(&g, mgr, &.{ 4, 8 }, 131);
    const sel_vals: [2]f32 = if (take_then) .{ 0.5, 1.5 } else .{ 1.5, 0.5 };
    const sel = try makeInputF32(&g, mgr, &.{2}, &sel_vals);
    const cond = try g.addArgMax(sel, -1);
    try g.beginRegion();
    const then_v = try g.addElemwiseBinary(.add, a, b);
    const then_r = try g.endRegion(&.{then_v});
    try g.beginRegion();
    const else_v = try g.addElemwiseBinary(.mul, a, b);
    const else_r = try g.endRegion(&.{else_v});
    const out = try g.addIf(cond, then_r, else_r);
    return finishProg(alloc, &g, mgr, out);
}

fn buildIfThen(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildIfCommon(alloc, mgr, true);
}
fn buildIfElse(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    return buildIfCommon(alloc, mgr, false);
}

test "gpu backend: if (then branch, gpu-computed cond) matches CPU" {
    try expectGpuMatchesCpu(buildIfThen, 4 * 8, 1e-6);
}

test "gpu backend: if (else branch, gpu-computed cond) matches CPU" {
    try expectGpuMatchesCpu(buildIfElse, 4 * 8, 1e-6);
}

/// Fixed-trip loop, no cond: the whole unrolled body records into one frame
/// with zero mid-program syncs; carried state advances via tensor-id swaps.
fn buildLoopFixed(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const carried = try makeInput(&g, mgr, &.{ 4, 8 }, 132);
    const inc = try makeInput(&g, mgr, &.{ 4, 8 }, 133);
    try g.beginRegion();
    const next = try g.addElemwiseBinary(.add, carried, inc);
    const body = try g.endRegion(&.{next});
    const out = try g.addLoop(carried, body, 4);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: loop (fixed trip count) matches CPU" {
    try expectGpuMatchesCpu(buildLoopFixed, 4 * 8, 1e-6);
}

/// Multi-carry loop with an early-exit predicate the GPU itself computes:
/// vec starts {0.0, 1.1} and gains {0.5, 0} per iteration, so argmax(vec)
/// flips from 1 to 0 on the third trip — the loop must stop there (not at
/// static_max=100). Exercises per-iteration flush + D2H predicate reads.
fn buildLoopEarlyExit(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const vec = try makeInputF32(&g, mgr, &.{2}, &.{ 0.0, 1.1 });
    const delta = try makeInputF32(&g, mgr, &.{2}, &.{ 0.5, 0.0 });
    const active = try makeInputI32(&g, mgr, &.{1}, &.{1});
    const acc = try makeInput(&g, mgr, &.{ 4, 8 }, 134);
    const ten = try makeInput(&g, mgr, &.{ 4, 8 }, 135);
    try g.beginRegion();
    const vec_next = try g.addElemwiseBinary(.add, vec, delta);
    const active_next = try g.addArgMax(vec_next, -1);
    const acc_next = try g.addElemwiseBinary(.add, acc, ten);
    const body = try g.endRegion(&.{ vec_next, active_next, acc_next });
    const outs = try g.addLoopMulti(&.{ vec, active, acc }, body, 100, 1, true);
    return finishProg(alloc, &g, mgr, outs[2]); // final acc: init + 3 * ten
}

test "gpu backend: loop (multi-carry, gpu-computed early exit) matches CPU" {
    try expectGpuMatchesCpu(buildLoopEarlyExit, 4 * 8, 1e-6);
}

/// The canonical decode-loop shape: i32 counter incremented in-body, `lt`
/// comparison as the continue predicate — all computed by the GPU's i32
/// elementwise kernels (5 iterations, static_max=100).
fn buildLoopCounter(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const iv = try makeInputI32(&g, mgr, &.{1}, &.{0});
    const one = try makeInputI32(&g, mgr, &.{1}, &.{1});
    const limit = try makeInputI32(&g, mgr, &.{1}, &.{5});
    const active = try makeInputI32(&g, mgr, &.{1}, &.{1});
    const acc = try makeInput(&g, mgr, &.{ 4, 8 }, 150);
    const ten = try makeInput(&g, mgr, &.{ 4, 8 }, 151);
    try g.beginRegion();
    const i_next = try g.addElemwiseBinary(.add, iv, one);
    const active_next = try g.addElemwiseBinary(.lt, i_next, limit);
    const acc_next = try g.addElemwiseBinary(.add, acc, ten);
    const body = try g.endRegion(&.{ i_next, active_next, acc_next });
    const outs = try g.addLoopMulti(&.{ iv, active, acc }, body, 100, 1, true);
    return finishProg(alloc, &g, mgr, outs[2]); // final acc: init + 5 * ten
}

test "gpu backend: loop (i32 counter + lt predicate on gpu) matches CPU" {
    try expectGpuMatchesCpu(buildLoopCounter, 4 * 8, 1e-6);
}

test "gpu backend: placed storage persists across session.execute calls" {
    const alloc = std.testing.allocator;

    var device = try testGpu();
    defer device.deinit();

    var gb = gpu.GpuBackend.init(alloc, &device);
    defer gb.deinit();

    // CPU reference for silu(a+b).
    var cpu_result: [COUNT]f32 = undefined;
    {
        var mgr = StorageManager.init(alloc);
        defer mgr.deinit();
        var built = try buildProgram(alloc, &mgr);
        defer built.prog.deinit();
        var cpu = aion.cpu.CpuBackend.init(alloc);
        defer cpu.deinit();
        try aion.program.materializeOnHost(&mgr, &built.prog);
        try cpu.backend().executeProgram(&built.prog, mgr.tensorStore());
        try readOutput(&mgr, built.out, cpu_result[0..]);
    }

    // One Session executes the same physically placed program twice. No implicit
    // staging or residency cache participates in either run.
    var mgr = StorageManager.init(alloc);
    defer mgr.deinit();
    var built = try buildProgram(alloc, &mgr);
    defer built.prog.deinit();
    try placeProgramOnGpu(&mgr, &built.prog, &gb);

    var session = try gb.backend().createSession();
    defer session.deinit();

    var run: usize = 0;
    while (run < 2) : (run += 1) {
        var gpu_result: [COUNT]f32 = undefined;
        try session.execute(&built.prog, mgr.tensorStore());
        try readPlacedOutput(&mgr, built.out, std.mem.sliceAsBytes(gpu_result[0..]));
        for (0..COUNT) |i| {
            try std.testing.expectApproxEqAbs(cpu_result[i], gpu_result[i], 1e-4);
        }
    }
}

// ---------------------------------------------------------------------------
// Control flow (If / Loop). Exercises the GPU predicate-read paths end-to-end
// against the CPU reference: a DEVICE-produced predicate (submit-without-poll
// then a single D2H poll), a HOST-resident predicate (read directly, no GPU
// stall, pending work stays batched), the zero-sync fixed-trip unrolled loop,
// and a per-iteration device predicate with loop-carried residency swaps.
// ---------------------------------------------------------------------------

fn writeI32Scalar(mgr: *StorageManager, id: TensorId, v: i32) !void {
    try mgr.writeFromPackedScalar(id, std.mem.asBytes(&v));
}
fn writeF32Scalar(mgr: *StorageManager, id: TensorId, v: f32) !void {
    try mgr.writeFromPackedScalar(id, std.mem.asBytes(&v));
}

/// If with a DEVICE-produced predicate: `cond = (x < y)` is computed on device,
/// so reading it drives the submit + single-poll readback path.
fn buildIfDeviceCond(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    const s1 = [_]usize{1};
    const x_id = try mgr.createTensor(.i32, &s1, .{});
    const y_id = try mgr.createTensor(.i32, &s1, .{});
    const a_id = try mgr.createTensor(.f32, &s1, .{});
    const b_id = try mgr.createTensor(.f32, &s1, .{});
    try writeI32Scalar(mgr, x_id, 1);
    try writeI32Scalar(mgr, y_id, 2); // 1 < 2 -> take `then`
    try writeF32Scalar(mgr, a_id, 3.0);
    try writeF32Scalar(mgr, b_id, 4.0);

    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try g.addInput(.i32, &s1);
    try g.bindExternal(x, x_id);
    const y = try g.addInput(.i32, &s1);
    try g.bindExternal(y, y_id);
    const a = try g.addInput(.f32, &s1);
    try g.bindExternal(a, a_id);
    const b = try g.addInput(.f32, &s1);
    try g.bindExternal(b, b_id);
    const cond = try g.addElemwiseBinary(.lt, x, y); // device-produced i32[1]

    try g.beginRegion();
    const then_v = try g.addElemwiseBinary(.add, a, b);
    const then_region = try g.endRegion(&[_]aion.graph.ValueId{then_v});
    try g.beginRegion();
    const else_v = try g.addElemwiseBinary(.sub, a, b);
    const else_region = try g.endRegion(&[_]aion.graph.ValueId{else_v});
    const out = try g.addIf(cond, then_region, else_region);
    try g.setOutputs(&[_]aion.graph.ValueId{out});

    const prog = try aion.program.compileGraph(alloc, &g, mgr, .init(.{ .kind = .gpu }, .row_major));
    return .{ .prog = prog, .out = prog.outputs[0] };
}

test "gpu backend: if (device-produced predicate) matches CPU" {
    try expectGpuMatchesCpu(buildIfDeviceCond, 1, 1e-5);
}

/// If with a HOST-resident predicate and unrelated device work already pending
/// (`pre = silu(a)`): the predicate is read directly with no GPU stall while the
/// pending compute stays batched — the clean-skip path.
fn buildIfHostCond(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    const s1 = [_]usize{1};
    const cond_id = try mgr.createTensor(.i32, &s1, .{});
    const a_id = try mgr.createTensor(.f32, &s1, .{});
    const b_id = try mgr.createTensor(.f32, &s1, .{});
    try writeI32Scalar(mgr, cond_id, 1); // host predicate -> take `then`
    try writeF32Scalar(mgr, a_id, 1.5);
    try writeF32Scalar(mgr, b_id, 0.25);

    var g = Graph.init(alloc);
    defer g.deinit();
    const cond = try g.addInput(.i32, &s1);
    try g.bindExternal(cond, cond_id);
    const a = try g.addInput(.f32, &s1);
    try g.bindExternal(a, a_id);
    const b = try g.addInput(.f32, &s1);
    try g.bindExternal(b, b_id);
    const pre = try g.addUnary(.silu, a); // device work pending before the If

    try g.beginRegion();
    const then_v = try g.addElemwiseBinary(.add, pre, b);
    const then_region = try g.endRegion(&[_]aion.graph.ValueId{then_v});
    try g.beginRegion();
    const else_v = try g.addElemwiseBinary(.sub, pre, b);
    const else_region = try g.endRegion(&[_]aion.graph.ValueId{else_v});
    const out = try g.addIf(cond, then_region, else_region);
    try g.setOutputs(&[_]aion.graph.ValueId{out});

    const prog = try aion.program.compileGraph(alloc, &g, mgr, .init(.{ .kind = .gpu }, .row_major));
    return .{ .prog = prog, .out = prog.outputs[0] };
}

test "gpu backend: if (host-resident predicate) matches CPU" {
    try expectGpuMatchesCpu(buildIfHostCond, 1, 1e-5);
}

/// Fixed-trip Loop (no cond): the whole unrolled body records into one frame and
/// submits once — zero predicate syncs — while carried state is swapped
/// device-side between iterations. Result: 1 + 2*4 = 9.
fn buildFixedTripLoop(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    const s1 = [_]usize{1};
    const carried_id = try mgr.createTensor(.f32, &s1, .{});
    const inc_id = try mgr.createTensor(.f32, &s1, .{});
    try writeF32Scalar(mgr, carried_id, 1.0);
    try writeF32Scalar(mgr, inc_id, 2.0);

    var g = Graph.init(alloc);
    defer g.deinit();
    const carried = try g.addInput(.f32, &s1);
    try g.bindExternal(carried, carried_id);
    const inc = try g.addInput(.f32, &s1);
    try g.bindExternal(inc, inc_id);
    try g.beginRegion();
    const next = try g.addElemwiseBinary(.add, carried, inc);
    const body = try g.endRegion(&[_]aion.graph.ValueId{next});
    const out = try g.addLoop(carried, body, 4);
    try g.setOutputs(&[_]aion.graph.ValueId{out});

    const prog = try aion.program.compileGraph(alloc, &g, mgr, .init(.{ .kind = .gpu }, .row_major));
    return .{ .prog = prog, .out = prog.outputs[0] };
}

test "gpu backend: fixed-trip loop matches CPU" {
    try expectGpuMatchesCpu(buildFixedTripLoop, 1, 1e-5);
}

/// Multi-carry Loop with a DEVICE-computed early-exit predicate re-evaluated each
/// iteration — the hot path: one submit + one D2H poll per iteration to read the
/// continue flag, carried state swapped device-side between iterations. Carries
/// i(i32)/acc(f32)/active(i32); stops once i reaches limit=3, so acc = 3*10 = 30.
fn buildEarlyExitLoop(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    const s1 = [_]usize{1};
    const i_id = try mgr.createTensor(.i32, &s1, .{});
    const acc_id = try mgr.createTensor(.f32, &s1, .{});
    const active_id = try mgr.createTensor(.i32, &s1, .{});
    const one_id = try mgr.createTensor(.i32, &s1, .{});
    const ten_id = try mgr.createTensor(.f32, &s1, .{});
    const limit_id = try mgr.createTensor(.i32, &s1, .{});
    try writeI32Scalar(mgr, i_id, 0);
    try writeF32Scalar(mgr, acc_id, 0.0);
    try writeI32Scalar(mgr, active_id, 1);
    try writeI32Scalar(mgr, one_id, 1);
    try writeF32Scalar(mgr, ten_id, 10.0);
    try writeI32Scalar(mgr, limit_id, 3);

    var g = Graph.init(alloc);
    defer g.deinit();
    const i_in = try g.addInput(.i32, &s1);
    try g.bindExternal(i_in, i_id);
    const acc_in = try g.addInput(.f32, &s1);
    try g.bindExternal(acc_in, acc_id);
    const active_in = try g.addInput(.i32, &s1);
    try g.bindExternal(active_in, active_id);
    const one = try g.addInput(.i32, &s1);
    try g.bindExternal(one, one_id);
    const ten = try g.addInput(.f32, &s1);
    try g.bindExternal(ten, ten_id);
    const limit = try g.addInput(.i32, &s1);
    try g.bindExternal(limit, limit_id);

    try g.beginRegion();
    const i_next = try g.addElemwiseBinary(.add, i_in, one);
    const acc_next = try g.addElemwiseBinary(.add, acc_in, ten);
    const active_next = try g.addElemwiseBinary(.lt, i_next, limit); // device i32 {0,1}
    const body = try g.endRegion(&[_]aion.graph.ValueId{ i_next, acc_next, active_next });
    const outs = try g.addLoopMulti(
        &[_]aion.graph.ValueId{ i_in, acc_in, active_in },
        body,
        100,
        2, // cond carry = `active`
        true, // check before body
    );
    try g.setOutputs(&[_]aion.graph.ValueId{outs[1]}); // acc

    const prog = try aion.program.compileGraph(alloc, &g, mgr, .init(.{ .kind = .gpu }, .row_major));
    return .{ .prog = prog, .out = prog.outputs[0] };
}

test "gpu backend: early-exit loop (device predicate) matches CPU" {
    try expectGpuMatchesCpu(buildEarlyExitLoop, 1, 1e-5);
}

// f16 kernels live in the SAME module as their f32 twins: the f16 entry points
// alias `array<f16>` onto the bindings the f32 entry points declare as
// `array<f32>`. That is only legal because a resource interface is per ENTRY
// POINT, not per module, and bind-group layouts here are auto-derived per
// pipeline (pipelines.zig). If a Naga upgrade ever tightens this to a
// module-scope rule, every f16 kernel in the backend stops compiling at once —
// so assert the pattern directly rather than discovering it through them.
test "gpu backend: f32/f16 storage may share a binding across entry points" {
    var device = try testGpu();
    defer device.deinit();
    var gb = gpu.GpuBackend.init(std.testing.allocator, &device);
    defer gb.deinit();
    const src =
        \\enable f16;
        \\@group(0) @binding(0) var<storage, read>       x: array<f32>;
        \\@group(0) @binding(1) var<storage, read_write> o: array<f32>;
        \\@group(0) @binding(0) var<storage, read>       xh: array<f16>;
        \\@group(0) @binding(1) var<storage, read_write> oh: array<f16>;
        \\@compute @workgroup_size(64)
        \\fn main_f32(@builtin(global_invocation_id) g: vec3<u32>) {
        \\    o[g.x] = x[g.x] + 1.0;
        \\}
        \\@compute @workgroup_size(64)
        \\fn main_f16(@builtin(global_invocation_id) g: vec3<u32>) {
        \\    oh[g.x] = f16(f32(xh[g.x]) + 1.0);
        \\}
    ;
    _ = try gb.pipes.get(.{ .name = "f16_shared_binding_probe", .wgsl = src }, "main_f32");
    _ = try gb.pipes.get(.{ .name = "f16_shared_binding_probe", .wgsl = src }, "main_f16");
}

// ---- f16 compute parity ------------------------------------------------------
//
// `shader-f16` is a required device feature (wgpu.zig), so f16 tensors are bound
// as native `array<f16>` rather than smuggled through u32 words. Each f16 kernel
// widens to f32, runs the SAME math its f32 twin runs, and rounds once on store —
// which is exactly what the CPU f16 kernels do, so these compare at tolerance 0.

fn buildUnaryF16(comptime op: aion.types.UnaryOp) fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg {
    return struct {
        fn build(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
            var g = Graph.init(alloc);
            defer g.deinit();
            // Odd length: the grid-stride tail must be handled per element, and an
            // odd count is exactly what a u32-word view could not have addressed.
            const x = try makeInputF16(&g, mgr, &.{ 3, 37 }, 41);
            // sqrt/log need a strictly positive domain; makeInputF16 spans [-2, 2).
            // sigmoid maps it into (0, 1) and is itself an f16 kernel under test.
            const src = switch (op) {
                .sqrt, .log => try g.addUnary(.sigmoid, x),
                else => x,
            };
            const y = try g.addUnary(op, src);
            return finishProg(alloc, &g, mgr, try g.addCast(y, .f32));
        }
    }.build;
}

test "gpu backend: unary relu (f16) matches CPU" {
    try expectGpuMatchesCpu(buildUnaryF16(.relu), 3 * 37, 0.0);
}

test "gpu backend: unary gelu (f16) matches CPU" {
    try expectGpuMatchesCpu(buildUnaryF16(.gelu), 3 * 37, 0.0);
}

test "gpu backend: unary silu (f16) matches CPU" {
    try expectGpuMatchesCpu(buildUnaryF16(.silu), 3 * 37, 0.0);
}

test "gpu backend: unary sigmoid (f16) matches CPU" {
    try expectGpuMatchesCpu(buildUnaryF16(.sigmoid), 3 * 37, 0.0);
}

test "gpu backend: unary tanh (f16) matches CPU" {
    try expectGpuMatchesCpu(buildUnaryF16(.tanh), 3 * 37, 0.0);
}

test "gpu backend: unary sqrt (f16) matches CPU" {
    try expectGpuMatchesCpu(buildUnaryF16(.sqrt), 3 * 37, 0.0);
}

test "gpu backend: unary log (f16) matches CPU" {
    try expectGpuMatchesCpu(buildUnaryF16(.log), 3 * 37, 0.0);
}

fn buildElemwiseF16(comptime op: aion.types.ElemwiseBinaryOp) fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg {
    return struct {
        fn build(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
            var g = Graph.init(alloc);
            defer g.deinit();
            const x = try makeInputF16(&g, mgr, &.{ 3, 37 }, 43);
            const y0 = try makeInputF16(&g, mgr, &.{ 3, 37 }, 47);
            // Keep the divisor away from zero: makeInputF16 straddles it.
            const y = switch (op) {
                .div => try g.addUnary(.sigmoid, y0),
                else => y0,
            };
            const out = try g.addElemwiseBinary(op, x, y);
            return finishProg(alloc, &g, mgr, try g.addCast(out, .f32));
        }
    }.build;
}

test "gpu backend: elementwise add (f16) matches CPU" {
    try expectGpuMatchesCpu(buildElemwiseF16(.add), 3 * 37, 0.0);
}

test "gpu backend: elementwise sub (f16) matches CPU" {
    try expectGpuMatchesCpu(buildElemwiseF16(.sub), 3 * 37, 0.0);
}

test "gpu backend: elementwise mul (f16) matches CPU" {
    try expectGpuMatchesCpu(buildElemwiseF16(.mul), 3 * 37, 0.0);
}

test "gpu backend: elementwise div (f16) matches CPU" {
    try expectGpuMatchesCpu(buildElemwiseF16(.div), 3 * 37, 0.0);
}

// Rank-1 `b` broadcast across each row of `a` -> the packed contiguous-suffix
// kernel; a [1, N] `b` against [M, N] -> the general strided broadcast kernel.
fn buildElemwiseSuffixF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInputF16(&g, mgr, &.{ 4, 21 }, 51);
    const bias = try makeInputF16(&g, mgr, &.{21}, 53);
    const out = try g.addElemwiseBinary(.add, x, bias);
    return finishProg(alloc, &g, mgr, try g.addCast(out, .f32));
}

test "gpu backend: elementwise suffix-broadcast add (f16) matches CPU" {
    try expectGpuMatchesCpu(buildElemwiseSuffixF16, 4 * 21, 0.0);
}

fn buildElemwiseBroadcastF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInputF16(&g, mgr, &.{ 5, 1, 9 }, 57);
    const y = try makeInputF16(&g, mgr, &.{ 1, 7, 9 }, 59);
    const out = try g.addElemwiseBinary(.mul, x, y);
    return finishProg(alloc, &g, mgr, try g.addCast(out, .f32));
}

test "gpu backend: elementwise strided-broadcast mul (f16) matches CPU" {
    try expectGpuMatchesCpu(buildElemwiseBroadcastF16, 5 * 7 * 9, 0.0);
}

// ---- f16 row-wise: softmax and norms, narrow and wide rows. Row statistics are f32 on both
// backends but the reduction ORDER differs (a 256-thread tree vs the CPU's SIMD
// lanes), so these compare at a tolerance rather than at 0 like the elementwise
// kernels; the tolerance is f16-scale, not f32-scale.

fn buildSoftmaxF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInputF16(&g, mgr, &.{ 5, 131 }, 221);
    return finishProg(alloc, &g, mgr, try g.addCast(try g.addSoftmax(x, -1), .f32));
}

test "gpu backend: softmax (f16) matches CPU" {
    try expectGpuMatchesCpu(buildSoftmaxF16, 5 * 131, 1e-4);
}

fn buildSoftmaxWideF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInputF16(&g, mgr, &.{ 5, 8203 }, 222);
    return finishProg(alloc, &g, mgr, try g.addCast(try g.addSoftmax(x, -1), .f32));
}

test "gpu backend: softmax over wide rows (f16) matches CPU" {
    try expectGpuMatchesCpu(buildSoftmaxWideF16, 5 * 8203, 1e-4);
}

fn buildRMSNormF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const width = 131;
    const x = try makeInputF16(&g, mgr, &.{ 5, width }, 223);
    const gamma = try makeInputF16(&g, mgr, &.{width}, 224);
    const beta = try makeInputF16(&g, mgr, &.{width}, 225);
    const out = try g.addRMSNorm(x, gamma, beta, 1e-5, &.{width});
    return finishProg(alloc, &g, mgr, try g.addCast(out, .f32));
}

test "gpu backend: rmsnorm (f16) matches CPU" {
    try expectGpuMatchesCpu(buildRMSNormF16, 5 * 131, 3e-3);
}

fn buildLayerNormF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const width = 131;
    const x = try makeInputF16(&g, mgr, &.{ 5, width }, 226);
    const gamma = try makeInputF16(&g, mgr, &.{width}, 227);
    const beta = try makeInputF16(&g, mgr, &.{width}, 228);
    const out = try g.addLayerNorm(x, gamma, beta, 1e-5, &.{width});
    return finishProg(alloc, &g, mgr, try g.addCast(out, .f32));
}

test "gpu backend: layernorm (f16) matches CPU" {
    try expectGpuMatchesCpu(buildLayerNormF16, 5 * 131, 3e-3);
}

fn buildRMSNormWideF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const width = 8203;
    const x = try makeInputF16(&g, mgr, &.{ 5, width }, 229);
    const gamma = try makeInputF16(&g, mgr, &.{width}, 230);
    const beta = try makeInputF16(&g, mgr, &.{width}, 231);
    const out = try g.addRMSNorm(x, gamma, beta, 1e-5, &.{width});
    return finishProg(alloc, &g, mgr, try g.addCast(out, .f32));
}

test "gpu backend: rmsnorm over wide rows (f16) matches CPU" {
    try expectGpuMatchesCpu(buildRMSNormWideF16, 5 * 8203, 3e-3);
}

fn buildRoPEF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    // [B, L, H, D] with an f16 activation and i32 positions, as a f16 KV cache
    // feeds it. Before this, an f16 rope forced a Cast on either side.
    const x = try makeInputF16(&g, mgr, &.{ 1, 3, 2, 16 }, 233);
    const pos = try makeInputI32(&g, mgr, &.{ 1, 3 }, &.{ 0, 1, 4 });
    const out = try g.addRoPE1D(x, pos, 10000.0, 1.0, 1.0);
    return finishProg(alloc, &g, mgr, try g.addCast(out, .f32));
}

test "gpu backend: rope1d (f16) matches CPU" {
    try expectGpuMatchesCpu(buildRoPEF16, 1 * 3 * 2 * 16, 2e-3);
}

fn buildArgMaxF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInputF16(&g, mgr, &.{ 3, 129 }, 235);
    return finishProg(alloc, &g, mgr, try g.addArgMax(x, -1));
}

test "gpu backend: argmax (f16) matches CPU" {
    try expectGpuMatchesCpuI32(buildArgMaxF16, 3);
}

// Wide single row -> the split partial/finish path, whose partial VALUES stay
// f32 in scratch so only stage 1 has an f16 twin.
fn buildArgMaxWideF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInputF16(&g, mgr, &.{ 1, 40001 }, 237);
    return finishProg(alloc, &g, mgr, try g.addArgMax(x, -1));
}

test "gpu backend: argmax wide row (f16) matches CPU" {
    try expectGpuMatchesCpuI32(buildArgMaxWideF16, 1);
}

// An ODD element count in an f16 tensor. The old word-pair cast rounded its
// dispatch up and let the last work item write a whole u32 — half of it past the
// logical extent. Element addressing removes the rounding, so this shape is now
// just an ordinary cast.
fn buildCastOddF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInput(&g, mgr, &.{ 1, 7 }, 239);
    const down = try g.addCast(x, .f16);
    return finishProg(alloc, &g, mgr, try g.addCast(down, .f32));
}

test "gpu backend: cast f32->f16->f32 with an odd element count matches CPU" {
    try expectGpuMatchesCpu(buildCastOddF16, 7, 0.0);
}

// f16 reductions read f16 data, accumulate in f32 and store f16 again, also through
// the f32 partials a wide whole-tensor reduce folds.
fn buildReduceAxisF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInputF16(&g, mgr, &.{ 7, 129 }, 241);
    const out = try g.addReduceAxis(.mean, x, -1);
    return finishProg(alloc, &g, mgr, try g.addCast(out, .f32));
}

test "gpu backend: reduce-axis mean (f16) matches CPU" {
    try expectGpuMatchesCpu(buildReduceAxisF16, 7, 1e-3);
}

fn buildReduceAxisWideF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try makeInputF16(&g, mgr, &.{ 7, 8203 }, 243);
    const out = try g.addReduceAxis(.sum, x, -1);
    return finishProg(alloc, &g, mgr, try g.addCast(out, .f32));
}

test "gpu backend: reduce-axis sum over wide rows (f16) matches CPU" {
    try expectGpuMatchesCpu(buildReduceAxisWideF16, 7, 5e-2);
}

/// The shapes of work the generated reduce kernels take: a row per output, a
/// strided column per output (inner axis and first axis), one short run, and one
/// run long enough to fold through partials.
const ReduceCase = struct { shape: []const usize, axis: ?i32, outputs: usize };
const reduce_cases = [_]ReduceCase{
    .{ .shape = &.{ 5, 23 }, .axis = -1, .outputs = 5 },
    .{ .shape = &.{ 6, 7, 9 }, .axis = 1, .outputs = 54 },
    .{ .shape = &.{ 300, 3 }, .axis = 0, .outputs = 3 },
    .{ .shape = &.{37}, .axis = null, .outputs = 1 },
    .{ .shape = &.{ 3, 5000 }, .axis = null, .outputs = 1 },
};

fn buildReduce(comptime op: aion.types.ReduceOp, comptime dtype: aion.types.DType, comptime case: ReduceCase) fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg {
    return struct {
        fn build(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
            var g = Graph.init(alloc);
            defer g.deinit();
            const x = switch (dtype) {
                .f32 => try makeInput(&g, mgr, case.shape, 311),
                .f16 => try makeInputF16(&g, mgr, case.shape, 312),
                .i32 => try makeInputI32Pattern(&g, mgr, case.shape, 313),
                else => unreachable,
            };
            const r = if (case.axis) |a| try g.addReduceAxis(op, x, a) else try g.addReduce(op, x);
            return finishProg(alloc, &g, mgr, if (dtype == .f16) try g.addCast(r, .f32) else r);
        }
    }.build;
}

test "gpu backend: every reduce op, dtype and shape of work matches CPU" {
    inline for (.{ .sum, .mean, .max, .min }) |op| {
        inline for (reduce_cases) |case| {
            // Max and min pick an element, so they match exactly; a sum's rounding
            // depends on the order it adds in.
            const tol: f32 = switch (op) {
                .sum => 2e-2,
                .mean => 1e-4,
                else => 0,
            };
            try expectGpuMatchesCpu(buildReduce(op, .f32, case), case.outputs, tol);
            // An f16 result rounds to a step of up to 1/32 at these magnitudes.
            try expectGpuMatchesCpu(buildReduce(op, .f16, case), case.outputs, if (op == .sum) 0.1 else tol);
            if (op != .mean) try expectGpuMatchesCpuI32(buildReduce(op, .i32, case), case.outputs);
        }
    }
}

fn buildReduceInfinite(comptime op: aion.types.ReduceOp) fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg {
    return struct {
        fn build(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
            var g = Graph.init(alloc);
            defer g.deinit();
            const inf = std.math.inf(f32);
            const data = [_]f32{ -inf, -inf, -inf, inf, inf, inf, -inf, 1, inf };
            const id = try mgr.createTensor(.f32, &.{ 3, 3 }, .{});
            try mgr.writeFromPackedScalar(id, std.mem.sliceAsBytes(&data));
            const x = try g.addInput(.f32, &.{ 3, 3 });
            try g.bindExternal(x, id);
            return finishProg(alloc, &g, mgr, try g.addReduceAxis(op, x, -1));
        }
    }.build;
}

test "gpu backend: max and min of infinite rows are infinite, as on the CPU" {
    // A row of -inf has max -inf, not the most negative finite value: reducing
    // starts from the true identity.
    try expectGpuMatchesCpu(buildReduceInfinite(.max), 3, 0);
    try expectGpuMatchesCpu(buildReduceInfinite(.min), 3, 0);
}

/// Views the generated kernel takes: permutations that keep the innermost axis
/// (rows copy), that swap the two innermost (tiles on the CPU), and others;
/// zero and reflected padding on inner and outer axes; even and odd f16 extents
/// (word-addressed or not).
const ViewCase = struct {
    shape: []const usize,
    perm: ?[]const usize = null,
    before: []const usize = &.{},
    after: []const usize = &.{},
    mode: aion.types.PadMode = .zero,
};
const view_cases = [_]ViewCase{
    .{ .shape = &.{ 2, 3, 4, 6 }, .perm = &.{ 0, 2, 1, 3 } },
    .{ .shape = &.{ 3, 40, 37 }, .perm = &.{ 0, 2, 1 } },
    .{ .shape = &.{ 2, 3, 5 }, .perm = &.{ 2, 0, 1 } },
    .{ .shape = &.{ 3, 6 }, .before = &.{ 1, 2 }, .after = &.{ 2, 0 } },
    .{ .shape = &.{ 3, 6 }, .before = &.{ 2, 3 }, .after = &.{ 1, 5 }, .mode = .reflect },
    .{ .shape = &.{ 2, 7, 4 }, .before = &.{ 1, 0, 0 }, .after = &.{ 0, 0, 0 } },
    .{ .shape = &.{ 2, 7, 4 }, .before = &.{ 0, 2, 0 }, .after = &.{ 0, 3, 0 }, .mode = .reflect },
    .{ .shape = &.{ 2, 5 }, .before = &.{ 0, 3 }, .after = &.{ 0, 1 } },
};

fn buildView(comptime dtype: aion.types.DType, comptime case: ViewCase) fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg {
    return struct {
        fn build(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
            var g = Graph.init(alloc);
            defer g.deinit();
            const x = switch (dtype) {
                .f32 => try makeInput(&g, mgr, case.shape, 401),
                .f16 => try makeInputF16(&g, mgr, case.shape, 402),
                .i32 => try makeInputI32Pattern(&g, mgr, case.shape, 403),
                else => unreachable,
            };
            const v = if (case.perm) |p| try g.addViewPermute(x, p) else try g.addPad(x, case.before, case.after, case.mode);
            return finishProg(alloc, &g, mgr, if (dtype == .f16) try g.addCast(v, .f32) else v);
        }
    }.build;
}

fn viewLen(comptime case: ViewCase) usize {
    var n: usize = 1;
    for (case.shape, 0..) |d, i| n *= d + (if (case.perm == null) case.before[i] + case.after[i] else 0);
    return n;
}

test "gpu backend: every permutation and padding shape matches CPU, f32 f16 i32" {
    inline for (view_cases) |case| {
        try expectGpuMatchesCpu(buildView(.f32, case), viewLen(case), 0);
        try expectGpuMatchesCpu(buildView(.f16, case), viewLen(case), 0);
        try expectGpuMatchesCpuI32(buildView(.i32, case), viewLen(case));
    }
}

// f16 QUERY (attn_row_qf16 / attn_split_qf16). The output stays f32 on both
// backends; the CPU accepts any mix of f16/f32 for q/k/v, so these graphs used to
// compile and then hard-fail on the GPU with `Unsupported`.
fn buildMHAQueryF16(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const q = try makeInputF16(&g, mgr, &.{ 1, 2, 2, 16 }, 253);
    const k = try makeInputF16(&g, mgr, &.{ 1, 64, 1, 16 }, 254);
    const v = try makeInputF16(&g, mgr, &.{ 1, 64, 1, 16 }, 255);
    const pos = try makeInputI32(&g, mgr, &.{ 1, 2 }, &.{ 48, 49 });
    const end = try makeInputI32(&g, mgr, &.{1}, &.{50});
    const out = try g.addAttention(q, k, v, .{ .query_positions = pos, .kv_lengths = end }, 0.25, .sliding(19, 0), 30.0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: cached GQA attention (f16 query and caches) matches CPU" {
    try expectGpuMatchesCpu(buildMHAQueryF16, 1 * 2 * 2 * 16, 2e-5);
}

// Mixed: f16 query against f32 caches, which the CPU also accepts.
fn buildMHAQueryF16CacheF32(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const q = try makeInputF16(&g, mgr, &.{ 1, 2, 2, 16 }, 256);
    const k = try makeInput(&g, mgr, &.{ 1, 64, 1, 16 }, 257);
    const v = try makeInput(&g, mgr, &.{ 1, 64, 1, 16 }, 258);
    const pos = try makeInputI32(&g, mgr, &.{ 1, 2 }, &.{ 48, 49 });
    const end = try makeInputI32(&g, mgr, &.{1}, &.{50});
    const out = try g.addAttention(q, k, v, .{ .query_positions = pos, .kv_lengths = end }, 0.25, .causal, 0.0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: cached GQA attention (f16 query, f32 caches) matches CPU" {
    try expectGpuMatchesCpu(buildMHAQueryF16CacheF32, 1 * 2 * 2 * 16, 2e-5);
}

// Long cache -> the split-K path, so `attn_split_qf16` is covered too.
fn buildMHAQueryF16SplitK(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const q = try makeInputF16(&g, mgr, &.{ 1, 2, 4, 32 }, 259);
    const k = try makeInput(&g, mgr, &.{ 1, 2048, 2, 32 }, 260);
    const v = try makeInput(&g, mgr, &.{ 1, 2048, 2, 32 }, 261);
    const pos = try makeInputI32(&g, mgr, &.{ 1, 2 }, &.{ 1990, 1991 });
    const end = try makeInputI32(&g, mgr, &.{1}, &.{1992});
    const out = try g.addAttention(q, k, v, .{ .query_positions = pos, .kv_lengths = end }, 0.1767767, .causal, 0.0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: cached GQA attention (f16 query, split-K) matches CPU" {
    try expectGpuMatchesCpu(buildMHAQueryF16SplitK, 1 * 2 * 4 * 32, 2e-5);
}

// ---- odd-width f16 rows ------------------------------------------------------
//
// A row whose byte length is 2 mod 4 has no u32 word offset, so the word kernels
// in gather.wgsl could not address it and these shapes returned `Unsupported`
// while the CPU ran them. `shader-f16` gives 2-byte addressing, and each op now
// falls to an element-addressed twin exactly when the row is odd. An EVEN f16 row
// still takes the word path, so the tests above continue to cover that.

// D = 33: an odd embedding width.
fn buildGatherRowsF16Odd(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const table = try g.addCast(try makeInput(&g, mgr, &.{ 64, 33 }, 262), .f16);
    const idx = try makeInputI32(&g, mgr, &.{ 2, 5 }, &GATHER_IDX);
    const out = try g.addCast(try g.addGather(table, idx, 0, 0), .f32);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: gather rows (f16 table, odd width) matches CPU" {
    try expectGpuMatchesCpu(buildGatherRowsF16Odd, 2 * 5 * 33, 1e-6);
}

// width = 1: the per-token scalar gather. Ordinary, and previously rejected.
fn buildGatherBatchedF16Width1(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const data = try g.addCast(try makeInput(&g, mgr, &.{ 2, 64, 1 }, 263), .f16);
    const idx = try makeInputI32(&g, mgr, &.{ 2, 5 }, &GATHER_IDX);
    const out = try g.addCast(try g.addGather(data, idx, 1, 1), .f32);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: batched gather (f16, width 1) matches CPU" {
    try expectGpuMatchesCpu(buildGatherBatchedF16Width1, 2 * 5 * 1, 1e-6);
}

fn buildGatherBatchedF16Odd(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const data = try g.addCast(try makeInput(&g, mgr, &.{ 2, 64, 7 }, 264), .f16);
    const idx = try makeInputI32(&g, mgr, &.{ 2, 5 }, &GATHER_IDX);
    const out = try g.addCast(try g.addGather(data, idx, 1, 1), .f32);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: batched gather (f16, odd width) matches CPU" {
    try expectGpuMatchesCpu(buildGatherBatchedF16Odd, 2 * 5 * 7, 1e-6);
}

// Scatter into an f16 buffer of odd row width, with a DEVICE-computed index —
// the decode emit shape, which must not force a host round-trip either.
fn buildScatterF16Odd(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const buf = try g.addCast(try makeInput(&g, mgr, &.{ 8, 5 }, 265), .f16);
    const base = try makeInputI32(&g, mgr, &.{1}, &.{5});
    const zero = try makeInputI32(&g, mgr, &.{1}, &.{0});
    const idx = try g.addElemwiseBinary(.add, base, zero); // device-computed index
    const src = try g.addCast(try makeInput(&g, mgr, &.{5}, 266), .f16);
    const out = try g.addCast(try g.addScatter(buf, idx, src, 0, 0), .f32);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: row scatter (f16, odd width, device index) matches CPU" {
    try expectGpuMatchesCpu(buildScatterF16Odd, 8 * 5, 0.0);
}

// head_dim = 17: an odd f16 KV row. This gate sat ahead of BOTH the device and
// the record-time path, so the shape had no way through at all.
fn buildKVAppendF16Odd(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const cache = try g.addCast(try makeInput(&g, mgr, &.{ 1, 8, 2, 17 }, 267), .f16);
    const new_kv = try g.addCast(try makeInput(&g, mgr, &.{ 1, 3, 2, 17 }, 268), .f16);
    const end = try makeInputI32(&g, mgr, &.{1}, &.{2});
    const out = try g.addCast(try g.addSequenceAppend(cache, new_kv, end), .f32);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: kv-cache append (f16, odd head dim) matches CPU" {
    try expectGpuMatchesCpu(buildKVAppendF16Odd, 1 * 8 * 2 * 17, 0.0);
}

// Copy on an f16 tensor whose LOGICAL byte length is 2 mod 4 (33 elements). The
// buffer-to-buffer copy rounds to the allocator's own 4-byte granularity.
fn buildCopyF16OddLen(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const x = try g.addCast(try makeInput(&g, mgr, &.{ 1, 33 }, 269), .f16);
    const out = try g.addCast(try g.addCopy(x), .f32);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: copy (f16, odd element count) matches CPU" {
    try expectGpuMatchesCpu(buildCopyF16OddLen, 33, 0.0);
}

test "gpu backend: max pool preserves NaNs, f32 and f16" {
    const alloc = std.testing.allocator;
    var device = try testGpu();
    defer device.deinit();
    inline for (.{ f32, f16 }) |T| {
        const dtype: aion.types.DType = if (T == f32) .f32 else .f16;
        const shape = [_]usize{ 2, 5, 7, 3 };
        var values: [2 * 5 * 7 * 3]T = undefined;
        for (&values, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast(i % 19)) - 9);
        values[17] = std.math.nan(T);
        for ([_]bool{ false, true }) |ceil| {
            var g = Graph.init(alloc);
            defer g.deinit();
            var gb = gpu.GpuBackend.init(alloc, &device);
            defer gb.deinit();
            var mgr = StorageManager.init(alloc);
            defer mgr.deinit();
            const id = try mgr.createTensor(dtype, &shape, .{});
            try mgr.writeFromPackedScalar(id, std.mem.sliceAsBytes(&values));
            const x = try g.addInput(dtype, &shape);
            try g.bindExternal(x, id);
            const opts: @FieldType(aion.graph.Op, "Pool2D") = .{ .kernel_h = @as(usize, 2), .kernel_w = @as(usize, 3), .stride_h = @as(usize, 2), .stride_w = @as(usize, 2), .dilation_h = @as(usize, 2), .pad_top = @as(usize, 1), .pad_bottom = @as(usize, 1), .pad_left = @as(usize, 1), .pad_right = @as(usize, 1), .ceil_mode = ceil };
            const y = try g.addPool2D(x, opts);
            try g.setOutputs(&.{y});
            var prog = try aion.program.compileGraph(alloc, &g, &mgr, .init(.{ .kind = .gpu }, .row_major));
            defer prog.deinit();
            const oh: usize = 3;
            const ow: usize = 4;
            var actual: [2 * oh * ow * 3]T = undefined;
            var expected: @TypeOf(actual) = undefined;
            for (0..2) |b| for (0..oh) |h| for (0..ow) |w| for (0..3) |c| {
                var best: T = -std.math.inf(T);
                for (0..2) |kh| for (0..3) |kw| {
                    const ih = @as(isize, @intCast(h * 2 + kh * 2)) - 1;
                    const iw = @as(isize, @intCast(w * 2 + kw)) - 1;
                    if (ih < 0 or ih >= 5 or iw < 0 or iw >= 7) continue;
                    const v = values[((b * 5 + @as(usize, @intCast(ih))) * 7 + @as(usize, @intCast(iw))) * 3 + c];
                    if (std.math.isNan(v) or v > best) best = v;
                };
                expected[((b * oh + h) * ow + w) * 3 + c] = best;
            };
            var cpu = aion.cpu.CpuBackend.init(alloc);
            defer cpu.deinit();
            try aion.program.materializeOnHost(&mgr, &prog);
            try cpu.backend().executeProgram(&prog, mgr.tensorStore());
            try mgr.readToPackedScalar(prog.outputs[0], std.mem.sliceAsBytes(&actual));
            for (expected, actual) |e, v| {
                if (std.math.isNan(e)) try std.testing.expect(std.math.isNan(v)) else try std.testing.expectEqual(e, v);
            }
            try placeProgramOnGpu(&mgr, &prog, &gb);
            try gb.backend().executeProgram(&prog, mgr.tensorStore());
            try readPlacedOutput(&mgr, prog.outputs[0], std.mem.sliceAsBytes(&actual));
            for (expected, actual) |e, v| {
                if (std.math.isNan(e)) try std.testing.expect(std.math.isNan(v)) else try std.testing.expectEqual(e, v);
            }
        }
    }
}

// Dilation, uneven padding and a partial ceil-mode window at once.
fn buildAvgPool(comptime kind: @FieldType(@FieldType(aion.graph.Op, "Pool2D"), "kind"), comptime dtype: aion.types.DType) fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg {
    return struct {
        fn build(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
            var g = Graph.init(alloc);
            defer g.deinit();
            const x = try g.addCast(try makeInput(&g, mgr, &.{ 2, 6, 7, 3 }, 98), dtype);
            const y = try g.addPool2D(x, .{ .kind = kind, .kernel_h = 2, .kernel_w = 3, .stride_h = 2, .stride_w = 2, .dilation_h = 2, .pad_top = 1, .pad_right = 1, .ceil_mode = true });
            return finishProg(alloc, &g, mgr, try g.addCast(y, .f32));
        }
    }.build;
}

test "gpu backend: average pool matches CPU" {
    inline for (.{ .avg, .avg_unpadded }) |kind| {
        try expectGpuMatchesCpu(buildAvgPool(kind, .f32), 2 * 3 * 4 * 3, 1e-6);
        try expectGpuMatchesCpu(buildAvgPool(kind, .f16), 2 * 3 * 4 * 3, 2e-3);
    }
}

/// Softmax, argmax or top-k over the middle axis, which lowering moves to the end.
fn buildOverMiddleAxis(comptime op: enum { softmax, argmax, topk }) fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg {
    return struct {
        fn build(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
            var g = Graph.init(alloc);
            defer g.deinit();
            const x = try makeInput(&g, mgr, &.{ 3, 9, 5 }, 99);
            return finishProg(alloc, &g, mgr, switch (op) {
                .softmax => try g.addSoftmax(x, 1),
                .argmax => try g.addCast(try g.addArgMax(x, 1), .f32),
                .topk => (try g.addTopK(x, 4, 1, true))[0],
            });
        }
    }.build;
}

test "gpu backend: softmax, argmax and top-k over an interior axis match CPU" {
    try expectGpuMatchesCpu(buildOverMiddleAxis(.softmax), 3 * 9 * 5, 1e-6);
    try expectGpuMatchesCpu(buildOverMiddleAxis(.argmax), 3 * 5, 0.0);
    try expectGpuMatchesCpu(buildOverMiddleAxis(.topk), 3 * 4 * 5, 0.0);
}

// Rows of a table, rows per batch, and the general walk, all of i32.
fn buildGatherI32(comptime shape: []const usize, comptime axis: i32, comptime batch_dims: usize) fn (std.mem.Allocator, *StorageManager) anyerror!BuiltProg {
    return struct {
        fn build(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
            var g = Graph.init(alloc);
            defer g.deinit();
            var values: [70]i32 = undefined;
            for (&values, 0..) |*v, i| v.* = @as(i32, @intCast(i * 37)) - 1000;
            var n: usize = 1;
            for (shape) |d| n *= d;
            const data = try makeInputI32(&g, mgr, shape, values[0..n]);
            const idx = try makeInputI32(&g, mgr, &.{ 2, 3 }, GND_IDX[0..6]);
            return finishProg(alloc, &g, mgr, try g.addCast(try g.addGather(data, idx, axis, batch_dims), .f32));
        }
    }.build;
}

test "gpu backend: gather of i32 matches CPU" {
    try expectGpuMatchesCpu(buildGatherI32(&.{ 4, 7 }, 0, 0), 2 * 3 * 7, 0.0);
    try expectGpuMatchesCpu(buildGatherI32(&.{ 2, 5, 7 }, 1, 1), 2 * 3 * 7, 0.0);
    try expectGpuMatchesCpu(buildGatherI32(&.{ 4, 5 }, 1, 0), 4 * 2 * 3, 0.0);
}

fn buildRoundFloor(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    var twice: [64]i32 = undefined;
    for (&twice, 0..) |*v, i| v.* = @as(i32, @intCast(i)) - 32;
    const n = try g.addCast(try makeInputI32(&g, mgr, &.{ 1, 64 }, &twice), .f32);
    const two = try g.addCast(try makeInputI32(&g, mgr, &.{ 1, 1 }, &.{2}), .f32);
    const x = try g.addElemwiseBinary(.div, n, two); // every other value is a half
    return finishProg(alloc, &g, mgr, try g.addConcat(&.{ try g.addUnary(.round, x), try g.addUnary(.floor, x) }, 0));
}

test "gpu backend: round and floor match CPU" {
    try expectGpuMatchesCpu(buildRoundFloor, 2 * 64, 0.0);
}

// The general gather path: shapes the specialized row / batched-row steps decline.
// Each of these used to be a compile error, so the GPU kernel has no prior
// coverage; matching CPU is what says the flattened index walk agrees on both.
const GND_IDX: [6]i32 = .{ 1, 0, 2, 2, 1, 0 };

fn buildGatherNDInteriorAxis(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const data = try makeInput(&g, mgr, &.{ 4, 5, 6 }, 31);
    const idx = try makeInputI32(&g, mgr, &.{3}, GND_IDX[0..3]);
    const out = try g.addGather(data, idx, 1, 0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: general gather (interior axis, rank-1 indices) matches CPU" {
    try expectGpuMatchesCpu(buildGatherNDInteriorAxis, 4 * 3 * 6, 0.0);
}

fn buildGatherNDAxisPastBatch(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const data = try makeInput(&g, mgr, &.{ 2, 5, 4 }, 32);
    const idx = try makeInputI32(&g, mgr, &.{ 2, 3 }, GND_IDX[0..6]);
    const out = try g.addGather(data, idx, 2, 1);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: general gather (axis beyond batch_dims) matches CPU" {
    try expectGpuMatchesCpu(buildGatherNDAxisPastBatch, 2 * 5 * 3, 0.0);
}

fn buildGatherNDNegativeIndices(alloc: std.mem.Allocator, mgr: *StorageManager) !BuiltProg {
    var g = Graph.init(alloc);
    defer g.deinit();
    const data = try makeInput(&g, mgr, &.{ 6, 3 }, 33);
    // ONNX rules: negatives count from the end, on both backends.
    const neg = [_]i32{ 0, -1, -6, 2 };
    const idx = try makeInputI32(&g, mgr, &.{4}, neg[0..]);
    const out = try g.addGather(data, idx, 0, 0);
    return finishProg(alloc, &g, mgr, out);
}

test "gpu backend: general gather (ONNX negative indices) matches CPU" {
    try expectGpuMatchesCpu(buildGatherNDNegativeIndices, 4 * 3, 0.0);
}

// A readback larger than the staging budget is read in pieces: every byte arrives,
// odd tails included, and the pooled staging buffer stays within the budget.
test "gpu backend: batched readback splits regions past the staging budget" {
    const alloc = std.testing.allocator;
    var device = try testGpu();
    defer device.deinit();
    var gb = gpu.GpuBackend.init(alloc, &device);
    defer gb.deinit();
    const dev = gb.devmem.device();

    const lens = [_]usize{ 10, (70 << 20) + 2, 4099 };
    var bufs: [lens.len][]u8 = undefined;
    var got: [lens.len][]u8 = undefined;
    var regions: [lens.len]aion.device_memory.D2HRegion = undefined;
    for (lens, 0..) |len, i| {
        bufs[i] = try alloc.alloc(u8, len);
        got[i] = try alloc.alloc(u8, len);
        for (bufs[i], 0..) |*b, j| b.* = @truncate(j *% 131 +% i);
        const h = try dev.alloc(len, 64);
        try dev.copyH2D(h, 0, bufs[i]);
        regions[i] = .{ .dst = got[i], .handle = h };
    }
    defer for (bufs, got, regions) |b, g, r| {
        alloc.free(b);
        alloc.free(g);
        dev.free(r.handle);
    };

    try dev.copyD2HMany(&regions);
    for (bufs, got) |b, g| try std.testing.expectEqualSlices(u8, b, g);
    try std.testing.expect(gb.devmem.staging_cap <= 32 << 20);
}

// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! API-level device-selection tests. Part of the GPU test artifact against the
//! `aion` module (enable_gpu=true) — see `src/tests_gpu.zig` and `addGpuTest` in
//! build.zig. Every test skips
//! cleanly (`error.SkipZigTest`) when no GPU adapter is present (headless CI).
const std = @import("std");
const aion = @import("aion");
const api = aion.api;
const types = aion.types;

/// A context with one GPU (wgpu-native is linked into the test, see `addGpuTest`
/// in build.zig). No adapter (headless CI) skips the test.
fn gpuContext(alloc: std.mem.Allocator) !api.Context {
    try aion.gpu.wgpu.useLinked();
    return api.Context.init(alloc, .{ .gpus = &.{.{ .power = .high }} }) catch |e| switch (e) {
        error.BackendUnavailable => error.SkipZigTest,
        else => e,
    };
}

/// Build a small model `out = mean(relu(a @ b))` on `ctx` targeting `dev`, run it,
/// and return the scalar output.
fn runSmallModel(
    ctx: *api.Context,
    dev: api.DeviceSelector,
    a_t: api.Tensor,
    b_t: api.Tensor,
) !f32 {
    var bld = api.Builder.init(ctx);
    defer bld.deinit();

    const A = try bld.param(a_t);
    const B = try bld.param(b_t);
    const C = try bld.matmul(A, B, 1.0);
    const E = try bld.relu(C);
    const Out = try bld.reduce(.mean, E);

    var model = try ctx.compileOn(dev, &bld, &[_]api.TensorRef{Out}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    return out_t.readScalar(f32);
}

test "api: gpu model output matches cpu model (compileOn)" {
    const alloc = std.testing.allocator;

    var ctx = try gpuContext(alloc);
    defer ctx.deinit();

    const m: usize = 4;
    const k: usize = 8;
    const n: usize = 4;

    var a_vals: [m * k]f32 = undefined;
    var b_vals: [k * n]f32 = undefined;
    for (&a_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 5)) * 0.25;
    for (&b_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.5;

    const a_t = try ctx.fromF32(&[_]usize{ m, k }, &a_vals);
    const b_t = try ctx.fromF32(&[_]usize{ k, n }, &b_vals);

    const cpu_out = try runSmallModel(&ctx, .cpu, a_t, b_t);
    const gpu_out = try runSmallModel(&ctx, .{ .gpu = 0 }, a_t, b_t);

    try std.testing.expect(std.math.isFinite(gpu_out));
    try std.testing.expectApproxEqAbs(cpu_out, gpu_out, 1e-4);
}

fn runBatchedMatmul(
    ctx: *api.Context,
    dev: api.DeviceSelector,
    a_t: api.Tensor,
    b_t: api.Tensor,
) ![24]f32 {
    var bld = api.Builder.init(ctx);
    defer bld.deinit();

    const A = try bld.param(a_t); // [batch=2, seq=3, k=8]
    const B = try bld.param(b_t); // [k=8, n=4], broadcast over batch/seq
    const C = try bld.matmul(A, B, 1.0);

    var model = try ctx.compileOn(dev, &bld, &[_]api.TensorRef{C}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out = try session.runOutputTensor(&.{}, 0);
    var vals: [24]f32 = undefined;
    try out.read(&vals);
    return vals;
}

test "api: gpu batched matmul broadcasts rank-2 weight (matches cpu)" {
    const alloc = std.testing.allocator;

    var ctx = try gpuContext(alloc);
    defer ctx.deinit();

    var a_vals: [2 * 3 * 8]f32 = undefined;
    var b_vals: [8 * 4]f32 = undefined;
    for (&a_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.125;
    for (&b_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.25;

    const a_t = try ctx.fromF32(&.{ 2, 3, 8 }, &a_vals);
    const b_t = try ctx.fromF32(&.{ 8, 4 }, &b_vals);

    const cpu = try runBatchedMatmul(&ctx, .cpu, a_t, b_t);
    const gpu_out = try runBatchedMatmul(&ctx, .{ .gpu = 0 }, a_t, b_t);
    for (cpu, gpu_out) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-4);
}

/// Run a 2-step KV-cache "decode" on `dev`: an in-place `sequenceAppend` whose
/// output is io-aliased back to the `cache` input, so the cache is recurrent
/// state carried across runs. Returns the cache contents after both steps.
///
/// This is the path the device-resident-state change touches: on the GPU the
/// cache is a program output aliased in place to an input, so `execute` keeps it
/// device-resident across steps instead of flushing it each run, and reading it
/// back below performs an explicit D2H copy into a host mirror.
fn runKvCacheSteps(ctx: *api.Context, dev: api.DeviceSelector) ![8]f32 {
    var bld = api.Builder.init(ctx);
    defer bld.deinit();

    const Cache = try bld.name(try bld.input(.f32, &[_]usize{ 1, 4, 1, 2 }), "cache");
    const New = try bld.name(try bld.input(.f32, &[_]usize{ 1, 1, 1, 2 }), "new_kv");
    const End = try bld.name(try bld.input(.i32, &[_]usize{1}), "end");
    const Out = try bld.name(try bld.sequenceAppend(Cache, New, End), "cache_out");

    var model = try ctx.compileOn(dev, &bld, &[_]api.TensorRef{Out}, .{
        .output_aliases = &[_]api.OutputAlias{.{ .input = Cache, .output = Out }},
    });
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    // Seed the cache once with zeros; the io-alias then carries it across runs.
    const cache0 = try ctx.fromF32(&[_]usize{ 1, 4, 1, 2 }, &@as([8]f32, @splat(0)));
    try session.setState("cache", .{ .tensor = cache0 });

    const steps = [_]struct { end: i32, kv: [2]f32 }{
        .{ .end = 0, .kv = .{ 10.0, 11.0 } }, // -> cache[0]
        .{ .end = 1, .kv = .{ 20.0, 21.0 } }, // -> cache[1]
    };
    for (steps) |st| {
        const kv_t = try ctx.fromArray([1][1][1][2]f32{.{.{.{ st.kv[0], st.kv[1] }}}});
        const end_t = try ctx.fromArray([1]i32{st.end});
        try session.run(&.{ .{ .name = "new_kv", .value = .{ .tensor = kv_t } }, .{ .name = "end", .value = .{ .tensor = end_t } } });
    }

    // The cache slot is device-exclusive on a (discrete) GPU and host-backed on
    // CPU — i.e. migration actually happened, not a silent staged no-op.
    const on_gpu = std.meta.activeTag(dev) != .cpu;
    try std.testing.expectEqual(on_gpu, session.stateInputOnDevice("cache"));

    const out_t = try session.outputTensorAt(0);
    var vals: [8]f32 = undefined;
    try out_t.read(&vals);
    return vals;
}

test "api: gpu kv-cache decode carries device-resident state (matches cpu)" {
    const alloc = std.testing.allocator;

    var ctx = try gpuContext(alloc);
    defer ctx.deinit();

    const cpu = try runKvCacheSteps(&ctx, .cpu);
    const gpu = try runKvCacheSteps(&ctx, .{ .gpu = 0 });

    // Two tokens appended at positions 0 and 1; the rest of the cache stays zero.
    const want = [8]f32{ 10, 11, 20, 21, 0, 0, 0, 0 };
    try std.testing.expectEqualSlices(f32, &want, &cpu);
    try std.testing.expectEqualSlices(f32, &want, &gpu);
}

/// Exercise a recurrent alias whose output cannot reuse the input slot. Unlike
/// SequenceAppend, `state + delta` produces a distinct output tensor, so every
/// run must copy that result back into the device-resident state slot.
fn runNonInPlaceStateSteps(ctx: *api.Context, dev: api.DeviceSelector) ![4]f32 {
    var bld = api.Builder.init(ctx);
    defer bld.deinit();

    const State = try bld.name(try bld.input(.f32, &[_]usize{4}), "state");
    const Delta = try bld.name(try bld.input(.f32, &[_]usize{4}), "delta");
    const Next = try bld.name(try bld.add(State, Delta), "next_state");

    var model = try ctx.compileOn(dev, &bld, &[_]api.TensorRef{Next}, .{
        .output_aliases = &[_]api.OutputAlias{.{ .input = State, .output = Next }},
        .input_roles = &[_]api.InputRoleDecl{.{ .input = State, .kind = .state }},
    });
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    // State is deliberately unbound: the runtime allocates and zeroes it once.
    const delta = try ctx.fromArray([4]f32{ 1, 2, 3, 4 });
    try session.run(&.{.{ .name = "delta", .value = .{ .tensor = delta } }});
    try session.run(&.{.{ .name = "delta", .value = .{ .tensor = delta } }});

    const on_gpu = std.meta.activeTag(dev) != .cpu;
    try std.testing.expectEqual(on_gpu, session.stateInputOnDevice("state"));

    const out = try session.outputTensorAt(0);
    var vals: [4]f32 = undefined;
    try out.read(&vals);
    return vals;
}

test "api: non-in-place recurrent state carries on gpu without host-only copy" {
    const alloc = std.testing.allocator;

    var ctx = try gpuContext(alloc);
    defer ctx.deinit();

    const cpu = try runNonInPlaceStateSteps(&ctx, .cpu);
    const gpu = try runNonInPlaceStateSteps(&ctx, .{ .gpu = 0 });
    const want = [4]f32{ 2, 4, 6, 8 };
    try std.testing.expectEqualSlices(f32, &want, &cpu);
    try std.testing.expectEqualSlices(f32, &want, &gpu);
}

/// Grow-on-demand decode on `dev`: cache starts at capacity 2 and the runtime
/// grows its slot as appends cross capacity (up to 8). Returns the final cache.
fn runGrowableDecode(ctx: *api.Context, dev: api.DeviceSelector) ![8]f32 {
    var bld = api.Builder.init(ctx);
    defer bld.deinit();

    const Cache = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2, 1, 1 }), "cache");
    const New = try bld.name(try bld.input(.f32, &[_]usize{ 1, 1, 1, 1 }), "new");
    const End = try bld.name(try bld.input(.i32, &[_]usize{1}), "end");
    const Out = try bld.name(try bld.sequenceAppend(Cache, New, End), "cache_out");

    var model = try ctx.compileOn(dev, &bld, &[_]api.TensorRef{Out}, .{
        .output_aliases = &[_]api.OutputAlias{.{ .input = Cache, .output = Out }},
    });
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    try session.setStateInputPolicy("cache", .{ .growable = .{
        .initial_capacity_tokens = 2,
        .growth_numerator = 2,
        .growth_denominator = 1,
        .max_capacity_tokens = 8,
    } });

    const cache0 = try ctx.fromF32(&[_]usize{ 1, 2, 1, 1 }, &@as([2]f32, @splat(0)));

    try session.setState("cache", .{ .tensor = cache0 });

    var pos: i32 = 0;
    while (pos < 5) : (pos += 1) {
        const new_t = try ctx.fromArray([1][1][1][1]f32{.{.{.{@as(f32, @floatFromInt(pos + 1))}}}});
        const end_t = try ctx.fromArray([1]i32{pos});
        try session.run(&.{ .{ .name = "new", .value = .{ .tensor = new_t } }, .{ .name = "end", .value = .{ .tensor = end_t } } });
    }

    // Still device-exclusive after growth (the round-trip re-migrates to the device).
    const on_gpu = std.meta.activeTag(dev) != .cpu;
    try std.testing.expectEqual(on_gpu, session.stateInputOnDevice("cache"));

    const out = try session.outputTensorAt(0);
    var vals: [8]f32 = undefined;
    try out.read(&vals);
    return vals;
}

test "api: growable state grows device-resident on gpu (matches cpu)" {
    const alloc = std.testing.allocator;

    var ctx = try gpuContext(alloc);
    defer ctx.deinit();

    const cpu = try runGrowableDecode(&ctx, .cpu);
    const gpu = try runGrowableDecode(&ctx, .{ .gpu = 0 });

    const want = [8]f32{ 1, 2, 3, 4, 5, 0, 0, 0 };
    try std.testing.expectEqualSlices(f32, &want, &cpu);
    try std.testing.expectEqualSlices(f32, &want, &gpu);
}

test "api: device growth is frame-safe with an in-frame cache read" {
    // A cache-reading op (`pre = cache + cache`) is recorded into the SAME frame as
    // the growing `sequenceAppend`. Real decode has exactly this shape (attention
    // reads the cache, then the step appends). If growth frees the old device buffer
    // while `pre`'s recorded dispatch still references it, submitting the frame faults.
    // Running clean across the two growth steps (pos 2 and pos 4) exercises that path.
    const alloc = std.testing.allocator;

    var ctx = try gpuContext(alloc);
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const Cache = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2, 1, 1 }), "cache");
    const New = try bld.name(try bld.input(.f32, &[_]usize{ 1, 1, 1, 1 }), "new");
    const End = try bld.name(try bld.input(.i32, &[_]usize{1}), "end");
    const Pre = try bld.name(try bld.add(Cache, Cache), "pre"); // reads the cache buffer in-frame
    const Out = try bld.name(try bld.sequenceAppend(Cache, New, End), "cache_out");

    var model = try ctx.compileOn(.{ .gpu = 0 }, &bld, &[_]api.TensorRef{ Out, Pre }, .{
        .output_aliases = &[_]api.OutputAlias{.{ .input = Cache, .output = Out }},
    });
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    try session.setStateInputPolicy("cache", .{ .growable = .{
        .initial_capacity_tokens = 2,
        .growth_numerator = 2,
        .growth_denominator = 1,
        .max_capacity_tokens = 8,
    } });

    const cache0 = try ctx.fromF32(&[_]usize{ 1, 2, 1, 1 }, &@as([2]f32, @splat(0)));

    try session.setState("cache", .{ .tensor = cache0 });

    var pos: i32 = 0;
    while (pos < 5) : (pos += 1) {
        const new_t = try ctx.fromArray([1][1][1][1]f32{.{.{.{@as(f32, @floatFromInt(pos + 1))}}}});
        const end_t = try ctx.fromArray([1]i32{pos});
        try session.run(&.{ .{ .name = "new", .value = .{ .tensor = new_t } }, .{ .name = "end", .value = .{ .tensor = end_t } } });
    }

    const out = try session.outputTensorAt(0); // cache_out
    var vals: [8]f32 = undefined;
    try out.read(&vals);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1, 2, 3, 4, 5, 0, 0, 0 }, &vals);
}

/// A rolling KV cache driven through a wide prefill and a few decode steps on
/// `dev`, returning every attention output. Retained history is 7 and the cache
/// starts at 8 rows, so the 20-token prefill forces growth-with-rehash and the
/// decode steps then wrap repeatedly.
fn runRollingCacheSchedule(
    alloc: std.mem.Allocator,
    ctx: *api.Context,
    file: std.Io.File,
    dev: api.DeviceSelector,
    head_dim: usize,
    out: *std.ArrayList(f32),
) !void {
    var model = try ctx.loadModel(file, .{ .device = dev });
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    // The last chunk is a prefill that wraps the cache.
    const chunks = [_]usize{ 20, 1, 1, 1, 1, 1, 5, 1, 1, 12 };
    var pos: usize = 0;
    for (chunks) |width| {
        const tokens = try alloc.alloc(i32, width);
        defer alloc.free(tokens);
        const qkv = try alloc.alloc(f32, width * head_dim);
        defer alloc.free(qkv);
        for (0..width) |s| {
            tokens[s] = @intCast((pos + s) % 97);
            for (0..head_dim) |d| {
                qkv[s * head_dim + d] = @as(f32, @floatFromInt(((pos + s) * 7 + d * 3) % 23)) * 0.05 - 0.5;
            }
        }
        const given_1 = try ctx.from(&.{ 1, width }, tokens);
        const given_2 = try ctx.fromF32(&.{ 1, width, 1, head_dim }, qkv);
        const given_3 = try ctx.fromF32(&.{ 1, width, 1, head_dim }, qkv);
        try session.run(&.{ .{ .name = "tokens", .value = .{ .tensor = given_1 } }, .{ .name = "q", .value = .{ .tensor = given_2 } }, .{ .name = "kv", .value = .{ .tensor = given_3 } } });

        const got = try session.outputTensor("out");
        const values = try alloc.alloc(f32, width * head_dim);
        defer alloc.free(values);
        try got.read(values);
        try out.appendSlice(alloc, values);
        pos += width;
    }
}

test "api: a rolling kv cache decodes identically on gpu and cpu" {
    // 64-wide heads take the matrix prefill kernel where the device has one.
    for ([_]usize{ 4, 64 }) |head_dim| try expectRollingCacheMatches(head_dim);
}

fn expectRollingCacheMatches(head_dim: usize) !void {
    const alloc = std.testing.allocator;
    var ctx = try gpuContext(alloc);
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(std.testing.io, "rolling.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    {
        var bld = api.Builder.init(&ctx);
        defer bld.deinit();
        const Tokens = try bld.name(try bld.input(.i32, &.{ 1, 1 }), "tokens");
        try bld.symbolicDim(Tokens, 1, "S");
        const Q = try bld.name(try bld.input(.f32, &.{ 1, 1, 1, head_dim }), "q");
        try bld.symbolicDim(Q, 1, "S");
        const Kv = try bld.name(try bld.input(.f32, &.{ 1, 1, 1, head_dim }), "kv");
        try bld.symbolicDim(Kv, 1, "S");
        const Positions = try bld.name(try bld.input(.i32, &.{ 1, 1 }), "positions");
        try bld.symbolicDim(Positions, 1, "S");
        const WriteIndex = try bld.name(try bld.input(.i32, &.{1}), "cache_write_index");
        const VisibleEnd = try bld.name(try bld.input(.i32, &.{1}), "cache_visible_end");
        const KCache = try bld.name(try bld.input(.f32, &.{ 1, 2, 1, head_dim }), "k_cache");
        try bld.symbolicDim(KCache, 1, "L");
        const VCache = try bld.name(try bld.input(.f32, &.{ 1, 2, 1, head_dim }), "v_cache");
        try bld.symbolicDim(VCache, 1, "L");

        const KNext = try bld.name(try bld.sequenceAppend(KCache, try bld.copy(Kv), WriteIndex), "k_next");
        const VNext = try bld.name(try bld.sequenceAppend(VCache, try bld.relu(Kv), WriteIndex), "v_next");
        const Out = try bld.name(
            try bld.attention(Q, KNext, VNext, .{ .query_positions = Positions, .kv_lengths = VisibleEnd }, 0.5, .sliding(7, 0), 0.0),
            "out",
        );

        const cache_role: api.InputRoleDecl = .{
            .input = KCache,
            .kind = .sequence_cache,
            .axis = 1,
            .capacity_symbol = "L",
            .retained_history_tokens = 7,
        };
        var v_role = cache_role;
        v_role.input = VCache;
        try ctx.exportModel(file, &bld, &.{
            .{ .name = "out", .tensor = Out },
            .{ .name = "k_next", .tensor = KNext },
            .{ .name = "v_next", .tensor = VNext },
        }, .{
            .output_aliases = &.{
                .{ .input = KCache, .output = KNext },
                .{ .input = VCache, .output = VNext },
            },
            .input_roles = &.{
                .{ .input = Tokens, .kind = .tokens, .axis = 1 },
                .{ .input = Positions, .kind = .positions, .axis = 1 },
                .{ .input = WriteIndex, .kind = .cache_write_index },
                .{ .input = VisibleEnd, .kind = .cache_visible_end },
                cache_role,
                v_role,
            },
        });
    }

    var cpu: std.ArrayList(f32) = .empty;
    defer cpu.deinit(alloc);
    var gpu: std.ArrayList(f32) = .empty;
    defer gpu.deinit(alloc);
    try runRollingCacheSchedule(alloc, &ctx, file, .cpu, head_dim, &cpu);
    try runRollingCacheSchedule(alloc, &ctx, file, .{ .gpu = 0 }, head_dim, &gpu);

    try std.testing.expectEqual(cpu.items.len, gpu.items.len);
    for (cpu.items, gpu.items) |c, g| try std.testing.expectApproxEqAbs(c, g, 1e-5);
}

/// Top-k of one wide row on `dev` — the decode shape, where the row is a whole
/// vocabulary and only a handful of entries are wanted.
const TopKOut = struct { v: [8]f32, i: [8]i32 };

/// Builds its own param: a tensor is moved to the device it is compiled for, so a
/// single one cannot be shared between the cpu and gpu runs being compared.
fn runTopK(ctx: *api.Context, dev: api.DeviceSelector, vals: []const f32, k: usize, largest: bool) !TopKOut {
    var bld = api.Builder.init(ctx);
    defer bld.deinit();
    const src = try ctx.fromF32(&[_]usize{ 1, vals.len }, vals);
    const top = try bld.topk(try bld.param(src), k, -1, largest);
    var model = try ctx.compileOn(dev, &bld, &[_]api.TensorRef{ top.values, top.indices }, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();
    try session.run(&.{});

    var out: TopKOut = .{ .v = @splat(0), .i = @splat(0) };
    try (try session.outputTensorAt(0)).read(out.v[0..k]);
    try (try session.outputTensorAt(1)).read(out.i[0..k]);
    return out;
}

test "api: topk matches between gpu and cpu, values and indices" {
    const alloc = std.testing.allocator;

    var ctx = try gpuContext(alloc);
    defer ctx.deinit();

    // Wider than the split path's 4096-column segment, so this exercises
    // topk_partial + topk_finish rather than the single-workgroup kernel, with
    // deliberate duplicate maxima so the lowest-index tie-break has to agree
    // across devices rather than just the values.
    const n: usize = 40000;
    const vals = try alloc.alloc(f32, n);
    defer alloc.free(vals);
    for (vals, 0..) |*v, i| {
        const x: f32 = @floatFromInt((i * 7919) % 1000);
        v.* = x * 0.001;
    }
    vals[100] = 2.0;
    vals[9000] = 2.0; // ties with vals[100], and in a different 4096-column segment
    vals[42] = 3.0;

    for ([_]bool{ true, false }) |largest| {
        const cpu = try runTopK(&ctx, .cpu, vals, 6, largest);
        const gpu = try runTopK(&ctx, .{ .gpu = 0 }, vals, 6, largest);
        try std.testing.expectEqualSlices(f32, cpu.v[0..6], gpu.v[0..6]);
        try std.testing.expectEqualSlices(i32, cpu.i[0..6], gpu.i[0..6]);
    }

    // The known extremes, so this pins actual values rather than only agreement.
    const top = try runTopK(&ctx, .{ .gpu = 0 }, vals, 3, true);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 3.0, 2.0, 2.0 }, top.v[0..3]);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 42, 100, 9000 }, top.i[0..3]);
}

/// Runs the model in `file` on `dev` for one fixed input, returning its output.
fn runBranchModel(ctx: *api.Context, file: std.Io.File, dev: api.DeviceSelector, x: []const f32, out: []f32) !void {
    var model = try ctx.loadModel(file, .{ .device = dev });
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();
    const given_4 = try ctx.fromF32(&.{ 1, 4, 64 }, x);
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = given_4 } }});
    try (try session.outputTensor("out")).read(out);
}

// Weights load where the model runs, so on a GPU the `If` predicate below starts on
// the device while the host is what reads it; the quantized weight stays on the device.
test "api: a loaded weight read by the host as a predicate matches cpu on gpu" {
    const alloc = std.testing.allocator;
    var ctx = try gpuContext(alloc);
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(std.testing.io, "branch.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    var w_v: [64 * 64]f32 = undefined;
    for (&w_v, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) * 0.03;
    {
        var bld = api.Builder.init(&ctx);
        defer bld.deinit();
        const x = try bld.name(try bld.input(.f32, &.{ 1, 4, 64 }), "x");
        const cond = try bld.paramNamed(try ctx.from(&.{1}, &[_]i32{1}), "cond", .{});
        const w = try bld.paramNamed(try ctx.fromF32(&.{ 64, 64 }, &w_v), "w", .{ .quantize = .q8_0 });
        try bld.beginRegion();
        const then_r = try bld.endRegion(&.{try bld.matmul(x, try bld.permute(w, &.{ 1, 0 }), 1.0)});
        try bld.beginRegion();
        const else_r = try bld.endRegion(&.{x});
        const out = try bld.ifThenElse(cond, then_r, else_r);
        try ctx.exportModel(file, &bld, &.{.{ .name = "out", .tensor = out }}, .{});
    }

    var x_v: [4 * 64]f32 = undefined;
    for (&x_v, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 17)) * 0.1 - 0.8;
    var cpu: [4 * 64]f32 = undefined;
    var gpu: [4 * 64]f32 = undefined;
    try runBranchModel(&ctx, file, .cpu, &x_v, &cpu);
    try runBranchModel(&ctx, file, .{ .gpu = 0 }, &x_v, &gpu);
    // The taken branch is the matmul, not the identity.
    try std.testing.expect(!std.mem.eql(f32, &cpu, &x_v));
    // The cpu quantizes activations to int8 for a q8 matmul; the gpu keeps them f32.
    for (cpu, gpu) |c, g| try std.testing.expectApproxEqAbs(c, g, 1e-2);
}

// A GPU load uploads nothing: weights start as views of the file, and the first
// compile moves each one where it is read, once. A weight re-laid for the kernel is
// re-laid straight from the file, so its original never reaches the device; the
// re-laid copy there is its only copy.
test "api: a gpu load uploads each weight once, as its kernel reads it" {
    const alloc = std.testing.allocator;
    var ctx = try gpuContext(alloc);
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(std.testing.io, "lazy.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    const k: usize = 64;
    const n: usize = 64;
    var w_v: [k * n]f32 = undefined;
    for (&w_v, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.04;
    var b_v: [n]f32 = undefined;
    for (&b_v, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.01;
    {
        var bld = api.Builder.init(&ctx);
        defer bld.deinit();
        const x = try bld.name(try bld.input(.f32, &.{ 4, k }), "x");
        const w = try bld.paramNamed(try ctx.fromF32(&.{ k, n }, &w_v), "w", .{ .quantize = .q8_0 });
        const b = try bld.paramNamed(try ctx.fromF32(&.{n}, &b_v), "b", .{});
        const y = try bld.add(try bld.matmul(x, w, 1.0), b);
        try ctx.exportModel(file, &bld, &.{.{ .name = "y", .tensor = y }}, .{});
    }

    var x_v: [4 * k]f32 = undefined;
    for (&x_v, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) * 0.05 - 0.3;
    var want: [4 * n]f32 = undefined;
    {
        var cpu_model = try ctx.loadModel(file, .{});
        defer cpu_model.deinit();
        var cpu_model_session = try cpu_model.createSession();
        defer cpu_model_session.deinit();
        const given_5 = try ctx.fromF32(&.{ 4, k }, &x_v);
        try cpu_model_session.run(&.{.{ .name = "x", .value = .{ .tensor = given_5 } }});
        try (try cpu_model_session.outputTensor("y")).read(&want);
    }

    var model = try ctx.loadModel(file, .{ .device = .{ .gpu = 0 } });
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();
    const w_id = (try model.initializerTensorByDebugName("w")).tensorId();
    const b_id = (try model.initializerTensorByDebugName("b")).tensorId();
    // Loaded: both weights are views of the file on the host, nothing uploaded.
    for ([_]@TypeOf(w_id){ w_id, b_id }) |id| {
        try std.testing.expectEqual(.cpu, (try ctx.store.tensorDevice(id)).kind);
        try std.testing.expect((try ctx.store.getConst(id)).shared != null);
    }

    const given_6 = try ctx.fromF32(&.{ 4, k }, &x_v);
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = given_6 } }});
    var got: [4 * n]f32 = undefined;
    try (try session.outputTensor("y")).read(&got);
    // The cpu rounds x to int8 for a q8 matmul and the gpu keeps it f32.
    for (want, got) |c, g| try std.testing.expectApproxEqAbs(c, g, 3e-2);

    // The bias moved to the device once; the q8 weight lives only as its re-laid copy
    // there, its own storage released (never uploaded, so nothing to free on the device).
    try std.testing.expectEqual(.gpu, (try ctx.store.tensorDevice(b_id)).kind);
    const laid = ctx.store.derivedLocate(w_id) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(.gpu, (try ctx.store.tensorDevice(laid.result)).kind);
    try std.testing.expect(!try ctx.store.tensorHasBacking(w_id));
    try std.testing.expectEqual(.cpu, (try ctx.store.tensorDevice(w_id)).kind);
}

/// Runs the tied-table model in `file` on `dev`: the looked-up rows, then `x @ tableᵀ`.
fn runTiedModel(ctx: *api.Context, file: std.Io.File, dev: api.DeviceSelector, ids: []const i32, x: []const f32, rows: []f32, prod: []f32) !void {
    var model = try ctx.loadModel(file, .{ .device = dev });
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();
    const given_7 = try ctx.from(&.{ 1, ids.len }, ids);
    const given_8 = try ctx.fromF32(&.{ 2, 64 }, x);
    try session.run(&.{ .{ .name = "ids", .value = .{ .tensor = given_7 } }, .{ .name = "x", .value = .{ .tensor = given_8 } } });
    try (try session.outputTensor("rows")).read(rows);
    try (try session.outputTensor("prod")).read(prod);
}

// A table both looked up and contracted is re-laid once and read in that order by
// the lookup too, so each backend's lookup reads its own grouped order.
test "api: a tied q8 table looks up the same rows on gpu and cpu" {
    const alloc = std.testing.allocator;
    var ctx = try gpuContext(alloc);
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(std.testing.io, "tied.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    const n: usize = 128;
    var t_v: [n * 64]f32 = undefined;
    // Rows cycle through three magnitudes, so a row's block scale differs from its neighbours'.
    for (&t_v, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) * 0.02 * @as(f32, @floatFromInt((i / 64) % 3 + 1));
    {
        var bld = api.Builder.init(&ctx);
        defer bld.deinit();
        const ids = try bld.name(try bld.input(.i32, &.{ 1, 4 }), "ids");
        const x = try bld.name(try bld.input(.f32, &.{ 2, 64 }), "x");
        const table = try bld.paramNamed(try ctx.fromF32(&.{ n, 64 }, &t_v), "table", .{ .quantize = .q8_0 });
        const rows = try bld.gather(table, ids, 0, 0);
        const prod = try bld.matmul(x, try bld.permute(table, &.{ 1, 0 }), 1.0);
        try ctx.exportModel(file, &bld, &.{ .{ .name = "rows", .tensor = rows }, .{ .name = "prod", .tensor = prod } }, .{});
    }

    const ids = [_]i32{ 0, 33, 127, 64 };
    // Not periodic: a repeating x lines up the cpu's int8 rounding errors.
    var x_v: [2 * 64]f32 = undefined;
    var seed: u64 = 12345;
    for (&x_v) |*v| {
        seed = seed *% 6364136223846793005 +% 1442695040888963407;
        v.* = (@as(f32, @floatFromInt((seed >> 33) % 2000)) - 1000.0) * 0.0006;
    }
    var rows: [2][4 * 64]f32 = undefined;
    var prod: [2][2 * n]f32 = undefined;
    try runTiedModel(&ctx, file, .cpu, &ids, &x_v, &rows[0], &prod[0]);
    try runTiedModel(&ctx, file, .{ .gpu = 0 }, &ids, &x_v, &rows[1], &prod[1]);
    // Dequantizing a block is one multiply per value on either device.
    try std.testing.expectEqualSlices(f32, &rows[0], &rows[1]);
    for (rows[0][0..64], t_v[0..64]) |got, want| try std.testing.expectApproxEqAbs(want, got, 0.01);
    // The cpu rounds x to int8 for a q8 matmul and the gpu keeps it f32; over 64
    // terms that rounding stays well under this.
    for (prod[0], prod[1]) |c, g| try std.testing.expectApproxEqAbs(c, g, 3e-2);
}

// A q8 axis that ends inside a block: a matmul pads its activation and a lookup cuts
// its rows, so no kernel sees the partial block on either device.
test "api: a q8 weight whose axis ends inside a block matches between gpu and cpu" {
    const alloc = std.testing.allocator;
    var ctx = try gpuContext(alloc);
    defer ctx.deinit();

    const k = 48;
    const n = 32;
    var w_v: [n * k]f32 = undefined;
    for (&w_v, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 7) % 29)) - 14)) * 0.02;
    // One row takes the GEMV kernels, several the GEMM.
    for ([_]usize{ 1, 6 }) |m| {
        var x_v: [6 * k]f32 = undefined;
        for (&x_v, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 11) % 31)) - 15)) * 0.03;
        var got: [2][3][6 * k]f32 = @splat(@splat(@splat(0)));
        for ([_]api.DeviceSelector{ .cpu, .{ .gpu = 0 } }, &got) |dev, *out| {
            var bld = api.Builder.init(&ctx);
            defer bld.deinit();
            const x = try bld.param(try ctx.fromF32(&.{ m, k }, x_v[0 .. m * k]));
            const by_k = try bld.paramNamed(try ctx.fromF32(&.{ k, n }, &w_v), "by_k", .{ .quantize = .q8_0 });
            const by_row = try bld.paramNamed(try ctx.fromF32(&.{ n, k }, &w_v), "by_row", .{ .quantize = .q8_0 });
            const ids = try bld.param(try ctx.fromArray([1][4]i32{.{ 0, 31, 7, 16 }}));
            var model = try ctx.compileOn(dev, &bld, &.{
                try bld.matmul(x, by_k, 1.0),
                try bld.matmul(x, try bld.permute(by_row, &.{ 1, 0 }), 1.0),
                try bld.gather(by_row, ids, 0, 0),
            }, .{});
            defer model.deinit();
            var session = try model.createSession();
            defer session.deinit();
            try session.run(&.{});
            for (out, [_]usize{ m * n, m * n, 4 * k }, 0..) |*o, len, i| try (try session.outputTensorAt(i)).read(o[0..len]);
        }
        // The cpu rounds x to int8 for a q8 matmul and the gpu keeps it f32.
        for (0..2) |i| for (got[0][i], got[1][i]) |c, g| try std.testing.expectApproxEqAbs(c, g, 3e-2);
        try std.testing.expectEqualSlices(f32, &got[0][2], &got[1][2]);
        for (got[0][2][k..][0..k], w_v[31 * k ..][0..k]) |g, want| try std.testing.expectApproxEqAbs(want, g, 0.01);
    }
}

// A table that is only looked up, by indices the caller supplies, never reaches the
// device: the lookup runs on the host and its rows are uploaded. The same ids also
// index a table the device contracts, so both sides read them.
test "api: a table only looked up by an input stays on the host on gpu" {
    const alloc = std.testing.allocator;
    var ctx = try gpuContext(alloc);
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(std.testing.io, "lookup.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    const n: usize = 128;
    var only_v: [n * 64]f32 = undefined;
    var tied_v: [n * 64]f32 = undefined;
    for (&only_v, &tied_v, 0..) |*a, *b, i| {
        a.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) * 0.03;
        b.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) * 0.02;
    }
    {
        var bld = api.Builder.init(&ctx);
        defer bld.deinit();
        const ids = try bld.name(try bld.input(.i32, &.{ 1, 4 }), "ids");
        const x = try bld.name(try bld.input(.f32, &.{ 2, 64 }), "x");
        const only = try bld.paramNamed(try ctx.fromF32(&.{ n, 64 }, &only_v), "only", .{ .quantize = .q8_0 });
        const tied = try bld.paramNamed(try ctx.fromF32(&.{ n, 64 }, &tied_v), "tied", .{ .quantize = .q8_0 });
        const rows = try bld.add(try bld.gather(only, ids, 0, 0), try bld.gather(tied, ids, 0, 0));
        const prod = try bld.matmul(x, try bld.permute(tied, &.{ 1, 0 }), 1.0);
        try ctx.exportModel(file, &bld, &.{ .{ .name = "rows", .tensor = rows }, .{ .name = "prod", .tensor = prod } }, .{});
    }

    var x_v: [2 * 64]f32 = undefined;
    for (&x_v, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) * 0.05 - 0.3;
    // Two runs, each binding a new tensor: the second must not see the first's ids.
    const id_sets = [2][4]i32{ .{ 0, 33, 127, 64 }, .{ 5, 5, 90, 1 } };
    var rows: [2][2][4 * 64]f32 = undefined;
    for ([_]api.DeviceSelector{ .cpu, .{ .gpu = 0 } }, &rows) |dev, *dev_rows| {
        var model = try ctx.loadModel(file, .{ .device = dev });
        defer model.deinit();
        var session = try model.createSession();
        defer session.deinit();
        const given_9 = try ctx.fromF32(&.{ 2, 64 }, &x_v);
        for (id_sets, dev_rows) |ids, *out| {
            const given_10 = try ctx.from(&.{ 1, 4 }, &ids);
            try session.run(&.{ .{ .name = "x", .value = .{ .tensor = given_9 } }, .{ .name = "ids", .value = .{ .tensor = given_10 } } });
            try (try session.outputTensor("rows")).read(out);
        }
        if (dev == .cpu) continue;
        const only_id = (try model.initializerTensorByDebugName("only")).tensorId();
        try std.testing.expectEqual(.cpu, (try ctx.store.tensorDevice(only_id)).kind);
        try std.testing.expect((try ctx.store.getConst(only_id)).shared != null);
    }
    for (rows[0], rows[1]) |cpu, gpu| try std.testing.expectEqualSlices(f32, &cpu, &gpu);
    try std.testing.expect(!std.mem.eql(f32, &rows[1][0], &rows[1][1]));
}

/// Runs one GPU session `runs` times the way the C ABI does (holding the
/// context's lock, which the run lets go of while its program executes and the
/// output read while it waits on the device), checking the carried state after
/// every run: `2 * (run + 1) * scale` in every feature.
const GpuRunner = struct {
    session: *api.Session,
    x: api.Tensor,
    lock: *std.Io.Mutex,
    runs: usize,
    scale: f32,
    got: []f32,
    failure: ?anyerror = null,

    fn main(self: *GpuRunner) void {
        self.loop() catch |e| {
            self.failure = e;
        };
    }

    fn loop(self: *GpuRunner) !void {
        for (0..self.runs) |r| {
            std.Io.Threaded.mutexLockUncancelable(self.lock);
            defer std.Io.Threaded.mutexUnlock(self.lock);
            try self.session.runUnlocking(&.{.{ .name = "x", .value = .{ .tensor = self.x } }}, self.lock);
            const out = try self.session.outputTensorUnlocking("state_out", self.lock);
            try out.read(self.got);
            const want = 2.0 * @as(f32, @floatFromInt(r + 1)) * self.scale;
            for (self.got) |v| if (v != want) return error.TestUnexpectedResult;
        }
    }
};

// Sessions of one GPU model on several threads at once: each records into its
// own instance and reads back its own state, and none sees another's.
test "api: gpu sessions run on several threads at once" {
    const alloc = std.testing.allocator;
    var ctx = try gpuContext(alloc);
    defer ctx.deinit();

    const width = 256;
    const threads = 4;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(std.testing.io, "wide.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);
    {
        var bld = api.Builder.init(&ctx);
        defer bld.deinit();
        const w = try alloc.alloc(f32, width * width);
        defer alloc.free(w);
        @memset(w, 0);
        for (0..width) |i| w[i * width + i] = 2.0;
        const w_t = try ctx.fromF32(&.{ width, width }, w);
        const X = try bld.name(try bld.input(.f32, &.{ 1, width }), "x");
        const StateIn = try bld.name(try bld.input(.f32, &.{ 1, width }), "state_in");
        const W = try bld.name(try bld.param(w_t), "w");
        const StateOut = try bld.add(StateIn, try bld.matmul(X, W, 1.0));
        try ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{
            .{ .name = "state_out", .tensor = StateOut },
        }, .{ .output_aliases = &[_]api.OutputAlias{.{ .input = StateIn, .output = StateOut }} });
    }

    var model = try ctx.loadModel(file, .{ .device = .{ .gpu = 0 } });
    defer model.deinit();
    var lock: std.Io.Mutex = .init;

    var sessions: [threads]api.Session = undefined;
    var made: usize = 0;
    defer for (sessions[0..made]) |*s| s.deinit();
    var bufs: [threads][width]f32 = undefined;
    var runners: [threads]GpuRunner = undefined;
    for (&sessions, &runners, &bufs, 0..) |*s, *r, *buf, i| {
        s.* = try model.createSession();
        made += 1;
        const scale: f32 = @floatFromInt(i + 1);
        @memset(buf, scale);
        const x = try ctx.fromF32(&.{ 1, width }, buf);
        r.* = .{ .session = s, .x = x, .lock = &lock, .runs = 50, .scale = scale, .got = buf };
    }
    var handles: [threads]std.Thread = undefined;
    for (&handles, &runners) |*h, *r| h.* = try std.Thread.spawn(.{}, GpuRunner.main, .{r});
    for (handles) |h| h.join();
    for (runners) |r| if (r.failure) |e| return e;

    const stats = model.planCacheStats();
    try std.testing.expectEqual(@as(usize, 1), stats.entries);
    try std.testing.expectEqual(@as(u64, stats.instances), stats.builds);
}

/// Every elementwise op, in f32 and f16, over each broadcast pattern a `Map`
/// step reads: the same shape, a suffix row, a column (strided), a middle axis and
/// a single element. Returns each output, widened to f32, concatenated.
fn runEveryMap(ctx: *api.Context, dev: api.DeviceSelector, alloc: std.mem.Allocator) ![]f32 {
    var bld = api.Builder.init(ctx);
    defer bld.deinit();

    const Shape = []const usize;
    const pairs = [_][2]Shape{
        .{ &.{ 3, 5, 7 }, &.{ 3, 5, 7 } },
        .{ &.{ 3, 5, 7 }, &.{7} },
        .{ &.{ 3, 5, 7 }, &.{ 5, 1 } },
        .{ &.{ 3, 5, 7 }, &.{ 3, 1, 7 } },
        .{ &.{1}, &.{ 3, 5, 7 } },
    };
    var outs: std.ArrayList(api.TensorRef) = .empty;
    defer outs.deinit(alloc);

    for (pairs, 0..) |p, pi| {
        var na: usize = 1;
        for (p[0]) |d| na *= d;
        var nb: usize = 1;
        for (p[1]) |d| nb *= d;
        const av = try alloc.alloc(f32, na);
        defer alloc.free(av);
        const bv = try alloc.alloc(f32, nb);
        defer alloc.free(bv);
        // Positive and negative, never zero, so div and log stay finite where taken.
        for (av, 0..) |*v, i| v.* = (@as(f32, @floatFromInt((i * 7 + pi) % 23)) - 11.5) * 0.17;
        for (bv, 0..) |*v, i| v.* = (@as(f32, @floatFromInt((i * 5 + pi) % 19)) - 9.5) * 0.21;
        const a32 = try bld.param(try ctx.fromF32(p[0], av));
        const b32 = try bld.param(try ctx.fromF32(p[1], bv));

        inline for (.{ types.DType.f32, types.DType.f16 }) |dt| {
            const a = if (dt == .f32) a32 else try bld.cast(a32, dt);
            const b = if (dt == .f32) b32 else try bld.cast(b32, dt);
            inline for (.{ .add, .sub, .mul, .div, .max, .min }) |op|
                try outs.append(alloc, try bld.cast(try bld.elemwiseBinary(op, a, b), .f32));
            inline for (.{ .eq, .ne, .lt, .gt, .le, .ge }) |op|
                try outs.append(alloc, try bld.cast(try bld.elemwiseBinary(op, a, b), .f32));
            const cond = try bld.elemwiseBinary(.lt, a, b);
            try outs.append(alloc, try bld.cast(try bld.where(cond, a, b), .f32));
            inline for (.{ .relu, .gelu, .silu, .sigmoid, .tanh, .exp, .abs, .sin, .cos }) |op|
                try outs.append(alloc, try bld.cast(try bld.unary(op, a), .f32));
            const pos = try bld.unary(.abs, a);
            try outs.append(alloc, try bld.cast(try bld.unary(.sqrt, pos), .f32));
            try outs.append(alloc, try bld.cast(try bld.unary(.log, pos), .f32));
        }
        // i32: arithmetic, comparisons and a select between integers.
        const ai = try bld.cast(a32, .i32);
        const bi = try bld.cast(b32, .i32);
        inline for (.{ .add, .sub, .mul, .div, .max, .min, .eq, .lt, .ge }) |op|
            try outs.append(alloc, try bld.cast(try bld.elemwiseBinary(op, ai, bi), .f32));
        try outs.append(alloc, try bld.cast(try bld.where(try bld.elemwiseBinary(.gt, ai, bi), ai, bi), .f32));
    }

    var model = try ctx.compileOn(dev, &bld, outs.items, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();
    try session.run(&.{});

    var all: std.ArrayList(f32) = .empty;
    errdefer all.deinit(alloc);
    for (0..outs.items.len) |i| {
        const t = try session.outputTensorAt(i);
        const vals = try t.readAlloc(alloc, f32);
        defer alloc.free(vals);
        try all.appendSlice(alloc, vals);
    }
    return all.toOwnedSlice(alloc);
}

test "api: every elementwise op and broadcast pattern matches between gpu and cpu" {
    const alloc = std.testing.allocator;
    var ctx = try gpuContext(alloc);
    defer ctx.deinit();

    const cpu = try runEveryMap(&ctx, .cpu, alloc);
    defer alloc.free(cpu);
    const gpu = try runEveryMap(&ctx, .{ .gpu = 0 }, alloc);
    defer alloc.free(gpu);

    try std.testing.expectEqual(cpu.len, gpu.len);
    for (cpu, gpu, 0..) |c, g, i| {
        // f16 results differ by rounding between the backends' math; the rest by a
        // few ulps of the platforms' exp/sin/cos.
        const tol = 2e-3 * @max(1.0, @abs(c));
        if (!(@abs(c - g) <= tol)) {
            std.debug.print("element {d}: cpu {d} gpu {d}\n", .{ i, c, g });
            return error.TestExpectedApproxEqAbs;
        }
    }
}

// Changing an input's shape gives it a new device buffer, which may get the address of
// one just freed. A program's cached bind groups must not take it for the old buffer.
test "api: a gpu program run again after other shapes reads its new inputs" {
    const alloc = std.testing.allocator;
    var ctx = try gpuContext(alloc);
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const names = [_][]const u8{ "a", "b", "c", "d" };
    var in: [names.len]api.TensorRef = undefined;
    for (names, &in) |name, *r| {
        r.* = try bld.name(try bld.input(.f32, &.{ 1, 64 }), name);
        try bld.symbolicDim(r.*, 0, "rows");
    }
    const y = try bld.mul(try bld.add(try bld.mul(in[0], in[1]), in[2]), in[3]);
    var model = try ctx.compileOn(.{ .gpu = 0 }, &bld, &.{y}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    var bufs: [names.len][3 * 64]f32 = undefined;
    var got: [3 * 64]f32 = undefined;
    // Which freed address comes back depends on the order of the shapes: mix them.
    var prng = std.Random.DefaultPrng.init(0);
    for (0..60) |run| {
        const rows = prng.random().intRangeAtMost(usize, 1, 3);
        var given: [names.len]api.Input = undefined;
        for (names, &bufs, &given, 0..) |name, *buf, *g, i| {
            // Distinct per input and run, so reading any other buffer shows.
            @memset(buf, @floatFromInt(run * names.len + i + 1));
            g.* = .{ .name = name, .value = .{ .view = api.HostView.contiguous(.f32, &.{ rows, 64 }, std.mem.sliceAsBytes(buf[0 .. rows * 64])) } };
        }
        try session.run(&given);
        try (try session.outputTensorAt(0)).read(got[0 .. rows * 64]);
        const want = (bufs[0][0] * bufs[1][0] + bufs[2][0]) * bufs[3][0];
        for (got[0 .. rows * 64]) |v| try std.testing.expectEqual(want, v);
    }
    try std.testing.expectEqual(@as(u64, 3), model.planCacheStats().builds);
}

// A run leaves the weights on the device, the quantized one only in its kernel's
// order; the file is the one written before it, all the same.
test "api: a model exported after a gpu run is the one exported before it" {
    const alloc = std.testing.allocator;
    var ctx = try gpuContext(alloc);
    defer ctx.deinit();

    var vals: [64 * 64]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) * 0.07;
    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const x = try bld.name(try bld.input(.f32, &.{ 2, 64 }), "x");
    const w = try bld.paramNamed(try ctx.fromF32(&.{ 64, 64 }, &vals), "w", .{ .quantize = .q8_0 });
    const bias = try bld.paramNamed(try ctx.fromF32(&.{ 1, 64 }, vals[0..64]), "bias", .{});
    const y = try bld.add(try bld.matmul(x, try bld.permute(w, &.{ 1, 0 }), 1.0), bias);
    const outputs = [_]api.NamedTensorRef{.{ .name = "y", .tensor = y }};

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const before = try tmp.dir.createFile(io, "before.aion", .{ .read = true });
    defer before.close(io);
    try ctx.exportModel(before, &bld, &outputs, .{});

    var model = try ctx.compileOn(.{ .gpu = 0 }, &bld, &.{y}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();
    const given = try ctx.fromF32(&.{ 2, 64 }, vals[0..128]);
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = given } }});

    const after = try tmp.dir.createFile(io, "after.aion", .{ .read = true });
    defer after.close(io);
    try ctx.exportModel(after, &bld, &outputs, .{});

    const want = try tmp.dir.readFileAlloc(io, "before.aion", alloc, .unlimited);
    defer alloc.free(want);
    const got = try tmp.dir.readFileAlloc(io, "after.aion", alloc, .unlimited);
    defer alloc.free(got);
    try std.testing.expectEqualSlices(u8, want, got);
}

/// What a q8 weight of `shape`, its blocks along `axis`, is read through.
const QuantRead = union(enum) {
    /// `x[x_shape] @ w`, or `x @ wᵀ` for a weight whose blocks run along its rows.
    matmul: []const usize,
    /// Rows picked by indices the device computes.
    lookup,
};

/// Run `read` over the weight on the GPU, stored in q8 and in f32. The weight is whole
/// numbers with a 127 in every block, which q8 holds exactly, so the outputs agree.
fn expectQ8ReadsAsF32(ctx: *api.Context, shape: []const usize, axis: usize, read: QuantRead) !void {
    const alloc = std.testing.allocator;
    var count: usize = 1;
    for (shape) |d| count *= d;
    var stride: usize = 1;
    for (shape[axis + 1 ..]) |d| stride *= d;
    const weight = try alloc.alloc(f32, count);
    defer alloc.free(weight);
    for (weight, 0..) |*v, i| {
        const along = (i / stride) % shape[axis];
        v.* = if (along % 32 == 0) 127 else @as(f32, @floatFromInt((i * 37) % 255)) - 127;
    }

    var outputs: [2][]f32 = undefined;
    for (&outputs, [_]api.Builder.ParamOptions{ .{}, .{ .quantize = .q8_0 } }, 0..) |*out, opts, done| {
        errdefer for (outputs[0..done]) |o| alloc.free(o);
        var bld = api.Builder.init(ctx);
        defer bld.deinit();
        const w = try bld.paramNamed(try ctx.fromF32(shape, weight), "w", opts);
        const x_shape: []const usize = if (read == .matmul) read.matmul else &.{ 2, 3 };
        const x = try bld.name(try bld.input(if (read == .matmul) .f32 else .i32, x_shape), "x");
        const y = switch (read) {
            .matmul => try bld.matmul(x, if (axis == shape.len - 1) try bld.permute(w, &.{ 1, 0 }) else w, 1.0),
            .lookup => try bld.gather(w, try bld.add(x, x), 0, 0),
        };
        var model = try ctx.compileOn(.{ .gpu = 0 }, &bld, &.{y}, .{});
        defer model.deinit();
        var session = try model.createSession();
        defer session.deinit();

        var x_count: usize = 1;
        for (x_shape) |d| x_count *= d;
        const given = if (read == .matmul) blk: {
            const vals = try alloc.alloc(f32, x_count);
            defer alloc.free(vals);
            for (vals, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast((i * 5) % 9)) - 4);
            break :blk try ctx.fromF32(x_shape, vals);
        } else try ctx.fromArray([2][3]i32{ .{ 1, 0, 3 }, .{ 2, 1, 0 } });
        try session.run(&.{.{ .name = "x", .value = .{ .tensor = given } }});
        const got = try session.outputTensorAt(0);
        out.* = try alloc.alloc(f32, try got.elemCount());
        errdefer alloc.free(out.*);
        try got.read(out.*);
    }
    defer for (outputs) |o| alloc.free(o);
    // Sums of whole numbers, exact in f32.
    try std.testing.expectEqualSlices(f32, outputs[0], outputs[1]);
}

// A 34-byte block starts mid-word every other time, so an odd number of them in a row,
// a column or a whole weight is where a kernel walking pairs goes wrong.
test "api: a gpu reads q8 weights of any shape" {
    var ctx = try gpuContext(std.testing.allocator);
    defer ctx.deinit();
    // `[K, N]`, one row of A and several, N odd and K one block or three.
    for ([_]usize{ 1, 5, 40 }) |m| for ([_]usize{ 32, 96 }) |k| for ([_]usize{ 1, 7, 33 }) |n| {
        try expectQ8ReadsAsF32(&ctx, &.{ k, n }, 0, .{ .matmul = &.{ m, k } });
        try expectQ8ReadsAsF32(&ctx, &.{ n, k }, 1, .{ .matmul = &.{ m, k } });
    };
    // A matrix per batch, all of them or shared.
    for ([_]usize{ 1, 5, 40 }) |m| for ([_]usize{ 7, 64 }) |n| {
        try expectQ8ReadsAsF32(&ctx, &.{ 3, 32, n }, 1, .{ .matmul = &.{ 3, m, 32 } });
        try expectQ8ReadsAsF32(&ctx, &.{ 3, 32, n }, 1, .{ .matmul = &.{ 2, 3, m, 32 } });
        try expectQ8ReadsAsF32(&ctx, &.{ 2, 1, 32, n }, 2, .{ .matmul = &.{ 2, 3, m, 32 } });
    };
    for ([_]usize{ 32, 96, 128 }) |d| try expectQ8ReadsAsF32(&ctx, &.{ 9, d }, 1, .lookup);
}

// Past the binding limit a re-laid weight is several buffers, whose last holds the
// zero rows filling up its last group.
test "api: a gpu reads a q8 weight split over buffers, of a width that is not whole groups" {
    var ctx = try gpuContext(std.testing.allocator);
    defer ctx.deinit();
    ctx.gpu_devices[0].gpu.limits.max_storage_binding_bytes = 64 << 10;
    // 32 rows of 256 are 8704 bytes: five groups a buffer, and 10 or 70 rows after them.
    for ([_]usize{ 1, 5, 20 }) |m| for ([_]usize{ 170, 230 }) |n| {
        try expectQ8ReadsAsF32(&ctx, &.{ n, 256 }, 1, .{ .matmul = &.{ m, 256 } });
    };
}

// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");

const api = @import("api.zig");
const manager_mod = @import("../storage/manager.zig");
const package_file = @import("../storage/aion_file.zig");
const quantize = @import("../storage/quantize.zig");
const backend_utils = @import("../backend/utils.zig");
const types = @import("../backend/types.zig");
const fast = @import("../backend/cpu/kernels/fast_math.zig");

const nn = api.nn;

/// `vals` of `shape` quantized to q8_0 in one call over every block. Caller frees.
fn quantizeWhole(allocator: std.mem.Allocator, shape: []const usize, axis: usize, vals: []const f32) ![]u8 {
    const out = try allocator.alloc(u8, try backend_utils.packedBytes(.q8_0, shape, axis));
    errdefer allocator.free(out);
    try quantize.quantizeBlocks(.q8_0, shape, axis, vals, 0, 0, out);
    return out;
}

fn createTestFile(dir: std.Io.Dir, sub_path: []const u8, flags: std.Io.Dir.CreateFileOptions) !std.Io.File {
    return try dir.createFile(std.testing.io, sub_path, flags);
}

test "api: topk returns the k best values and their indices, sorted" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    // Row 0 has a repeated max so the tie-break is exercised: equal values must
    // come back lowest-index first.
    const vals = [_]f32{
        3.0,  9.0,  1.0, 9.0,  5.0,
        -1.0, -7.0, 0.5, -3.0, 2.0,
    };
    const src = try ctx.fromF32(&[_]usize{ 2, 5 }, &vals);

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const top = try bld.topk(try bld.param(src), 3, -1, true);
    var model = try ctx.compile(&bld, &[_]api.TensorRef{ top.values, top.indices }, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();
    try session.run(&.{});

    var got_v: [6]f32 = undefined;
    try (try session.outputTensorAt(0)).read(&got_v);
    var got_i: [6]i32 = undefined;
    try (try session.outputTensorAt(1)).read(&got_i);

    try std.testing.expectEqualSlices(f32, &[_]f32{ 9, 9, 5, 2, 0.5, -1 }, &got_v);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 1, 3, 4, 4, 2, 0 }, &got_i);
}

test "api: topk with largest=false returns the k smallest" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const src = try ctx.fromF32(&[_]usize{ 1, 5 }, &[_]f32{ 3.0, 9.0, 1.0, 9.0, 5.0 });
    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const bot = try bld.topk(try bld.param(src), 2, -1, false);
    var model = try ctx.compile(&bld, &[_]api.TensorRef{ bot.values, bot.indices }, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();
    try session.run(&.{});

    var got_v: [2]f32 = undefined;
    try (try session.outputTensorAt(0)).read(&got_v);
    var got_i: [2]i32 = undefined;
    try (try session.outputTensorAt(1)).read(&got_i);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1, 3 }, &got_v);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 2, 0 }, &got_i);
}

test "api: topk k == n is a full sort, and k == 1 agrees with argmax" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const raw = [_]f32{ 0.25, -4.0, 7.5, 7.5, 2.0, -0.5, 3.0, 1.0 };
    const src = try ctx.fromF32(&[_]usize{ 1, 8 }, &raw);

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const p = try bld.param(src);
    const all = try bld.topk(p, raw.len, -1, true);
    const one = try bld.topk(p, 1, -1, true);
    const am = try bld.argmax(p, -1);
    var model = try ctx.compile(&bld, &[_]api.TensorRef{ all.values, all.indices, one.indices, am }, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();
    try session.run(&.{});

    var sorted: [8]f32 = undefined;
    try (try session.outputTensorAt(0)).read(&sorted);
    var order: [8]i32 = undefined;
    try (try session.outputTensorAt(1)).read(&order);
    // Descending, and a permutation of the input: every index appears once.
    var seen: [8]bool = @splat(false);
    for (sorted[1..], 0..) |v, i| try std.testing.expect(v <= sorted[i]);
    for (order, sorted) |idx, v| {
        try std.testing.expect(!seen[@intCast(idx)]);
        seen[@intCast(idx)] = true;
        try std.testing.expectEqual(raw[@intCast(idx)], v);
    }

    var top1: [1]i32 = undefined;
    try (try session.outputTensorAt(2)).read(&top1);
    var argm: [1]i32 = undefined;
    try (try session.outputTensorAt(3)).read(&argm);
    try std.testing.expectEqual(argm[0], top1[0]);
}

test "api: topk survives an export/load round-trip" {
    // The op carries its indices output inside its attribute blob (the format has
    // no generic per-node extra-output list), so serialization is worth pinning.
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try createTestFile(tmp.dir, "topk.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    {
        var bld = api.Builder.init(&ctx);
        defer bld.deinit();
        const X = try bld.name(try bld.input(.f32, &.{ 1, 6 }), "x");
        const top = try bld.topk(X, 3, -1, true);
        try ctx.exportModel(file, &bld, &.{
            .{ .name = "values", .tensor = top.values },
            .{ .name = "indices", .tensor = top.indices },
        }, .{});
    }

    var model = try ctx.loadModel(file, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();
    const given_1 = try ctx.fromF32(&[_]usize{ 1, 6 }, &[_]f32{ 2, -1, 8, 8, 0, 4 });
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = given_1 } }});

    var got_v: [3]f32 = undefined;
    try (try session.outputTensor("values")).read(&got_v);
    var got_i: [3]i32 = undefined;
    try (try session.outputTensor("indices")).read(&got_i);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 8, 8, 4 }, &got_v);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 2, 3, 5 }, &got_i);
}

test "api: copy moves every element of a rank-4 tensor" {
    // A byte length taken from the leading two dims only silently truncated
    // rank-3+ copies, which a KV append then carried into the cache as stale bytes.
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var vals: [2 * 3 * 4]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)))) * 0.25 - 1.0;
    const src = try ctx.fromF32(&[_]usize{ 1, 2, 3, 4 }, &vals);

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const Out = try bld.copy(try bld.param(src));
    var model = try ctx.compile(&bld, &[_]api.TensorRef{Out}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out = try session.runOutputTensor(&.{}, 0);
    var got: [2 * 3 * 4]f32 = undefined;
    try out.read(&got);
    try std.testing.expectEqualSlices(f32, &vals, &got);
}

test "api: transpose swaps two axes, negative ones counted from the end" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var vals: [2 * 3 * 4]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @floatFromInt(i);
    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const x = try bld.param(try ctx.fromF32(&[_]usize{ 2, 3, 4 }, &vals));
    const t = try bld.transpose(x, -1, 0);
    try std.testing.expectEqualSlices(usize, &.{ 4, 3, 2 }, bld.knownShape(t).?);
    try std.testing.expectError(error.InvalidArgument, bld.transpose(x, 3, 0));
    var model = try ctx.compile(&bld, &[_]api.TensorRef{t}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    var got: [2 * 3 * 4]f32 = undefined;
    try (try session.runOutputTensor(&.{}, 0)).read(&got);
    for (0..4) |i| for (0..3) |j| for (0..2) |k| {
        try std.testing.expectEqual(vals[(k * 3 + j) * 4 + i], got[(i * 3 + j) * 2 + k]);
    };
}

test "api: build+compile+run (matmul/broadcast/relu/copy/reduce)" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    const m: usize = 2;
    const k: usize = 3;
    const n: usize = 4;

    const a_vals: []f32 = try allocator.alloc(f32, m * k);
    defer allocator.free(a_vals);
    const b_vals: []f32 = try allocator.alloc(f32, k * n);
    defer allocator.free(b_vals);
    const bias_vals: []f32 = try allocator.alloc(f32, n);
    defer allocator.free(bias_vals);

    for (0..m * k) |i| a_vals[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 2)) * 0.5;
    for (0..k * n) |i| b_vals[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i % 7))) - 3)) * 0.25;
    for (0..n) |i| bias_vals[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 1)) * 0.1;

    // Reference.
    var out_ref: f32 = 0.0;

    var c_ref: [m * n]f32 = undefined;
    var d_ref: [m * n]f32 = undefined;
    var e_ref: [m * n]f32 = undefined;
    var f_ref: [m * n]f32 = undefined;
    var g_ref: [m * n]f32 = undefined;

    // c = a @ b
    for (0..m) |i| {
        for (0..n) |j| {
            var acc: f32 = 0.0;
            for (0..k) |kk| {
                acc += a_vals[i * k + kk] * b_vals[kk * n + j];
            }
            c_ref[i * n + j] = acc;
        }
    }

    // d = c + bias
    for (0..m) |i| {
        for (0..n) |j| {
            d_ref[i * n + j] = c_ref[i * n + j] + bias_vals[j];
        }
    }

    // e = relu(d)
    for (0..m * n) |idx| {
        const x: f32 = d_ref[idx];
        e_ref[idx] = if (x > 0.0) x else 0.0;
    }

    // f = copy(e)
    @memcpy(f_ref[0 .. m * n], e_ref[0 .. m * n]);

    // g = f * f
    for (0..m * n) |idx| {
        g_ref[idx] = f_ref[idx] * f_ref[idx];
    }

    // out = mean(g)
    var sum: f32 = 0.0;
    for (0..m * n) |idx| sum += g_ref[idx];
    out_ref = sum / @as(f32, @floatFromInt(m * n));

    // API path.
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const a_t = try ctx.fromF32(&[_]usize{ m, k }, a_vals);
    const b_t = try ctx.fromF32(&[_]usize{ k, n }, b_vals);
    const bias_t = try ctx.fromF32(&[_]usize{n}, bias_vals);

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const A = try bld.param(a_t);
    const B = try bld.param(b_t);
    const Bias = try bld.param(bias_t);

    const C = try bld.matmul(A, B, 1.0);
    const D = try bld.add(C, Bias);
    const E = try bld.relu(D);
    const F = try bld.copy(E);
    const G = try bld.mul(F, F);
    const Out = try bld.reduce(.mean, G);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Out}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    const out_val: f32 = try out_t.readScalar(f32);

    try std.testing.expect(std.math.isFinite(out_val));
    try std.testing.expectApproxEqAbs(out_ref, out_val, 1e-5);
}

test "api: context constructors + tensor typed IO" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    // scalar()
    const s: api.Tensor = try ctx.scalar(f32, 3.25);
    try std.testing.expectEqual(@as(usize, 1), try s.elemCount());
    const s_val: f32 = try s.readScalar(f32);
    try std.testing.expectApproxEqAbs(@as(f32, 3.25), s_val, 0.0);

    // vector(): infer shape from values
    const v: api.Tensor = try ctx.vector([_]f32{ 1.0, 2.0, 3.0 });
    try std.testing.expectEqualSlices(usize, &[_]usize{3}, v.getShape());
    var v_out: [3]f32 = undefined;
    try v.read(&v_out);
    try std.testing.expectEqual(@as(f32, 1.0), v_out[0]);
    try std.testing.expectEqual(@as(f32, 2.0), v_out[1]);
    try std.testing.expectEqual(@as(f32, 3.0), v_out[2]);

    // matrix(): explicit 2D shape
    const m: api.Tensor = try ctx.matrix(2, 2, &[_]f32{ 1.0, 2.0, 3.0, 4.0 });
    try std.testing.expectEqualSlices(usize, &[_]usize{ 2, 2 }, m.getShape());

    // fromArray(): infer shape from nested array type
    const arr: [2][3]f32 = .{ .{ 1.0, 2.0, 3.0 }, .{ 4.0, 5.0, 6.0 } };
    const a: api.Tensor = try ctx.fromArray(arr);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 2, 3 }, a.getShape());

    var flat: [6]f32 = undefined;
    try a.read(&flat);
    try std.testing.expectEqual(@as(f32, 1.0), flat[0]);
    try std.testing.expectEqual(@as(f32, 6.0), flat[5]);

    const flat_alloc: []f32 = try a.readAlloc(allocator, f32);
    defer allocator.free(flat_alloc);
    try std.testing.expectEqual(@as(usize, 6), flat_alloc.len);
    try std.testing.expectEqual(@as(f32, 4.0), flat_alloc[3]);

    // Error paths: scalar read from non-scalar
    const nons: api.Tensor = try ctx.tensor(.f32, &[_]usize{2});
    try std.testing.expectError(manager_mod.StorageError.InvalidArgument, nons.readScalar(f32));

    // Error paths: type mismatch write
    const tf16: api.Tensor = try ctx.tensor(.f16, &[_]usize{1});
    const bad: [1]f32 = .{1.0};
    try std.testing.expectError(manager_mod.StorageError.InvalidArgument, tf16.write(bad[0..]));
}

test "api: i32 tensor typed IO + compile+run copy" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    // Create an i32 tensor from a Zig array (dtype inference).
    const in_t: api.Tensor = try ctx.vector([_]i32{ 10, -3, 7, 42 });
    try std.testing.expectEqual(types.DType.i32, in_t.getDType());
    try std.testing.expectEqualSlices(usize, &[_]usize{4}, in_t.getShape());

    // Roundtrip read/write for i32.
    var tmp: [4]i32 = undefined;
    try in_t.read(&tmp);
    try std.testing.expectEqual(@as(i32, 10), tmp[0]);
    try std.testing.expectEqual(@as(i32, -3), tmp[1]);
    try std.testing.expectEqual(@as(i32, 7), tmp[2]);
    try std.testing.expectEqual(@as(i32, 42), tmp[3]);

    // Compile a tiny model: out = copy(in)
    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const X = try bld.param(in_t);
    const Y = try bld.copy(X);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Y}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    try std.testing.expectEqual(types.DType.i32, out_t.getDType());
    try std.testing.expectEqualSlices(usize, &[_]usize{4}, out_t.getShape());

    var out_vals: [4]i32 = undefined;
    try out_t.read(&out_vals);
    try std.testing.expectEqualSlices(i32, &tmp, &out_vals);
}

test "api: reduceAxis mean over last dim" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const x_t: api.Tensor = try ctx.fromArray([2][3]f32{
        .{ 1.0, 2.0, 3.0 },
        .{ 4.0, 5.0, 6.0 },
    });

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.param(x_t);
    const Y: api.TensorRef = try bld.reduceAxis(.mean, X, -1);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Y}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    try std.testing.expectEqualSlices(usize, &[_]usize{2}, out_t.getShape());

    var out_vals: [2]f32 = undefined;
    try out_t.read(&out_vals);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), out_vals[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), out_vals[1], 1e-6);
}

test "api: elemwise broadcasting accepts a size-1 scalar operand" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const x_t: api.Tensor = try ctx.fromArray([2][3]f32{
        .{ 1.0, 2.0, 3.0 },
        .{ 4.0, 5.0, 6.0 },
    });
    // A single-element vector, not a [3] one: it broadcasts over every column.
    const k_t: api.Tensor = try ctx.fromF32(&[_]usize{1}, &[_]f32{0.5});

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.param(x_t);
    const K: api.TensorRef = try bld.param(k_t);
    const Scaled: api.TensorRef = try bld.mul(X, K);
    const Shifted: api.TensorRef = try bld.add(Scaled, K);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Shifted}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 2, 3 }, out_t.getShape());

    var out_vals: [6]f32 = undefined;
    try out_t.read(&out_vals);
    const want: [6]f32 = .{ 1.0, 1.5, 2.0, 2.5, 3.0, 3.5 }; // x*0.5 + 0.5
    for (want, 0..) |w, i| try std.testing.expectApproxEqAbs(w, out_vals[i], 1e-6);
}

test "api: scalar broadcast covers every element of a wide tensor" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const rows: usize = 3;
    const cols: usize = 200;
    const x_vals: []f32 = try allocator.alloc(f32, rows * cols);
    defer allocator.free(x_vals);
    for (x_vals, 0..) |*v, i| v.* = @floatFromInt(i % 17);

    const x_t: api.Tensor = try ctx.fromF32(&[_]usize{ rows, cols }, x_vals);
    const k_t: api.Tensor = try ctx.fromF32(&[_]usize{1}, &[_]f32{0.25});

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.param(x_t);
    const K: api.TensorRef = try bld.param(k_t);
    const Y: api.TensorRef = try bld.mul(X, K);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Y}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    const out_vals: []f32 = try allocator.alloc(f32, rows * cols);
    defer allocator.free(out_vals);
    try out_t.read(out_vals);

    for (x_vals, 0..) |xv, i| {
        try std.testing.expectApproxEqAbs(xv * 0.25, out_vals[i], 1e-6);
    }
}

test "api: elemwise broadcasting rejects a mismatched vector length" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const x_t: api.Tensor = try ctx.fromArray([2][3]f32{
        .{ 1.0, 2.0, 3.0 },
        .{ 4.0, 5.0, 6.0 },
    });
    // 2 is neither the last dim (3) nor 1, so it stays an error.
    const bad_t: api.Tensor = try ctx.fromF32(&[_]usize{2}, &[_]f32{ 1.0, 2.0 });

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.param(x_t);
    const B: api.TensorRef = try bld.param(bad_t);
    try std.testing.expectError(error.ShapeMismatch, bld.mul(X, B));
}

test "api: squeeze and unsqueeze roundtrip" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const x_t: api.Tensor = try ctx.fromArray([1][2][1][3]f32{
        .{
            .{
                .{ 1.0, 2.0, 3.0 },
            },
            .{
                .{ 4.0, 5.0, 6.0 },
            },
        },
    });

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.param(x_t);

    const S: api.TensorRef = try bld.squeeze(X, null);
    const U0: api.TensorRef = try bld.unsqueeze(S, 0);
    const U1: api.TensorRef = try bld.unsqueeze(U0, 2);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{ U1, S }, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_u: api.Tensor = try session.runOutputTensor(&.{}, 0);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 2, 1, 3 }, out_u.getShape());

    var out_u_vals: [1 * 2 * 1 * 3]f32 = undefined;
    try out_u.read(&out_u_vals);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 }, out_u_vals[0..]);

    const out_s: api.Tensor = try session.outputTensorAt(1);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 2, 3 }, out_s.getShape());

    // Invalid squeeze axis (dimension != 1): with eager per-op inference this now
    // fails at the offending op call, not at compile.
    var bld_bad = api.Builder.init(&ctx);
    defer bld_bad.deinit();
    const X_bad: api.TensorRef = try bld_bad.param(x_t);
    const S_bad: api.TensorRef = try bld_bad.squeeze(X_bad, null);
    try std.testing.expectError(error.ShapeMismatch, bld_bad.squeeze(S_bad, 1));
}

test "api.nn: Conv1D bind+forward" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    // NLC input: [batch=1, length=4, channels=1]
    const x_t: api.Tensor = try ctx.fromArray([1][4][1]f32{
        .{
            .{1.0},
            .{2.0},
            .{3.0},
            .{4.0},
        },
    });

    // Weight: [k=1, c_in=1, c_out=1] => identity for stride=1, pad=0.
    const w_t: api.Tensor = try ctx.fromArray([1][1][1]f32{
        .{.{1.0}},
    });

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.param(x_t);

    const conv: nn.Conv1D = .{ .weight = w_t };

    const Y: api.TensorRef = try conv.forward(&bld, X);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Y}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 4, 1 }, out_t.getShape());

    var out_vals: [4]f32 = undefined;
    try out_t.read(out_vals[0..]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), out_vals[0], 0.0);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), out_vals[1], 0.0);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), out_vals[2], 0.0);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), out_vals[3], 0.0);
}

test "api: generic nd slice" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const x_t: api.Tensor = try ctx.fromArray([2][3][4]f32{
        .{
            .{ 1.0, 2.0, 3.0, 4.0 },
            .{ 5.0, 6.0, 7.0, 8.0 },
            .{ 9.0, 10.0, 11.0, 12.0 },
        },
        .{
            .{ 13.0, 14.0, 15.0, 16.0 },
            .{ 17.0, 18.0, 19.0, 20.0 },
            .{ 21.0, 22.0, 23.0, 24.0 },
        },
    });

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.param(x_t);
    const S: api.TensorRef = try bld.slice(X, &[_]usize{ 1, 1, 0 }, &[_]usize{ 1, 2, 3 });

    var model = try ctx.compile(&bld, &[_]api.TensorRef{S}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 2, 3 }, out_t.getShape());

    var out_vals: [1 * 2 * 3]f32 = undefined;
    try out_t.read(&out_vals);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 17.0, 18.0, 19.0, 21.0, 22.0, 23.0 }, out_vals[0..]);
}

test "api: concat and stack" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const a_t: api.Tensor = try ctx.fromArray([2][2]f32{ .{ 1.0, 2.0 }, .{ 3.0, 4.0 } });
    const b_t: api.Tensor = try ctx.fromArray([2][1]f32{ .{10.0}, .{20.0} });

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const A: api.TensorRef = try bld.param(a_t);
    const B: api.TensorRef = try bld.param(b_t);

    const C: api.TensorRef = try bld.concat(&[_]api.TensorRef{ A, B }, 1);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{C}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_c: api.Tensor = try session.runOutputTensor(&.{}, 0);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 2, 3 }, out_c.getShape());
    var c_vals: [6]f32 = undefined;
    try out_c.read(&c_vals);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1.0, 2.0, 10.0, 3.0, 4.0, 20.0 }, c_vals[0..]);

    var bld2 = api.Builder.init(&ctx);
    defer bld2.deinit();
    const A2: api.TensorRef = try bld2.param(a_t);
    const B2: api.TensorRef = try bld2.param(a_t);
    const S: api.TensorRef = try bld2.stack(&[_]api.TensorRef{ A2, B2 }, 0);

    var model2 = try ctx.compile(&bld2, &[_]api.TensorRef{S}, .{});
    defer model2.deinit();
    var model2_session = try model2.createSession();
    defer model2_session.deinit();

    const out_s: api.Tensor = try model2_session.runOutputTensor(&.{}, 0);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 2, 2, 2 }, out_s.getShape());
    var s_vals: [8]f32 = undefined;
    try out_s.read(&s_vals);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0 }, s_vals[0..]);
}

test "api: model outputCount/outputTensor + builder.name" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const m_dim: usize = 2;
    const n_dim: usize = 3;

    const a_t: api.Tensor = try ctx.fromArray([2][2]f32{ .{ 1.0, 2.0 }, .{ 3.0, 4.0 } });
    const b_t: api.Tensor = try ctx.fromArray([2][3]f32{ .{ 0.5, -1.0, 2.0 }, .{ 1.5, 0.0, -0.5 } });

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const A0: api.TensorRef = try bld.param(a_t);
    const A: api.TensorRef = try bld.name(A0, "A");
    const B: api.TensorRef = try bld.param(b_t);

    const C: api.TensorRef = try bld.matmul(A, B, 1.0);
    const Y: api.TensorRef = try bld.relu(C);
    const Mean: api.TensorRef = try bld.reduce(.mean, C);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{ Mean, Y }, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    try std.testing.expectEqual(@as(usize, 2), model.outputCount());

    const out0_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    const out0: f32 = try out0_t.readScalar(f32);
    try std.testing.expect(std.math.isFinite(out0));

    const out1_t: api.Tensor = try session.outputTensorAt(1);
    try std.testing.expectEqual(types.DType.f32, out1_t.getDType());
    try std.testing.expectEqualSlices(usize, &[_]usize{ m_dim, n_dim }, out1_t.getShape());

    var y_vals: [m_dim * n_dim]f32 = undefined;
    try out1_t.read(&y_vals);
    for (y_vals) |v0| try std.testing.expect(std.math.isFinite(v0));
}

test "api: fromPackedQuant rejects non-quant dtype" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const dummy: [1]u8 = .{0};
    try std.testing.expectError(error.InvalidArgument, ctx.fromPackedQuant(.f32, &[_]usize{ 1, 1 }, 0, dummy[0..]));
}

test "api.nn: mini resnet (conv/residual/linear/softmax)" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    // Dimensions (NHWC conv): [N,H,W,C]
    const N: usize = 1;
    const H: usize = 4;
    const W: usize = 4;
    const C: usize = 3;
    const K: usize = 3;
    const Cout: usize = C; // keep channels constant for residual add
    const classes: usize = 5;

    // Allocate and fill deterministic inputs/weights.
    const x_vals: []f32 = try allocator.alloc(f32, N * H * W * C);
    defer allocator.free(x_vals);
    const w1_vals: []f32 = try allocator.alloc(f32, K * K * C * Cout);
    defer allocator.free(w1_vals);
    const b1_vals: []f32 = try allocator.alloc(f32, Cout);
    defer allocator.free(b1_vals);
    const w2_vals: []f32 = try allocator.alloc(f32, K * K * C * Cout);
    defer allocator.free(w2_vals);
    const b2_vals: []f32 = try allocator.alloc(f32, Cout);
    defer allocator.free(b2_vals);
    const fc_w_vals: []f32 = try allocator.alloc(f32, 1 * classes);
    defer allocator.free(fc_w_vals);
    const fc_b_vals: []f32 = try allocator.alloc(f32, classes);
    defer allocator.free(fc_b_vals);

    for (0..x_vals.len) |i| {
        const m11: usize = i % 11;
        x_vals[i] = (@as(f32, @floatFromInt(@as(i32, @intCast(m11)))) - 5.0) * 0.05;
    }
    for (0..w1_vals.len) |i| {
        const m13: usize = i % 13;
        w1_vals[i] = (@as(f32, @floatFromInt(@as(i32, @intCast(m13)))) - 6.0) * 0.01;
    }
    for (0..w2_vals.len) |i| {
        const m17: usize = i % 17;
        w2_vals[i] = (@as(f32, @floatFromInt(@as(i32, @intCast(m17)))) - 8.0) * 0.01;
    }
    for (0..b1_vals.len) |i| b1_vals[i] = (@as(f32, @floatFromInt(@as(i32, @intCast(i)) - 1))) * 0.02;
    for (0..b2_vals.len) |i| b2_vals[i] = (@as(f32, @floatFromInt(@as(i32, @intCast(i)) - 1))) * 0.015;
    for (0..fc_w_vals.len) |i| {
        const m19: usize = i % 19;
        fc_w_vals[i] = (@as(f32, @floatFromInt(@as(i32, @intCast(m19)))) - 9.0) * 0.005;
    }
    for (0..fc_b_vals.len) |i| fc_b_vals[i] = (@as(f32, @floatFromInt(@as(i32, @intCast(i)) - 2))) * 0.01;

    // Reference implementation (naive conv2d NHWC, residual block, reduce->linear, softmax).
    var y1_ref: [N * H * W * Cout]f32 = undefined;
    var a1_ref: [N * H * W * Cout]f32 = undefined;
    var y2_ref: [N * H * W * Cout]f32 = undefined;
    var y3_ref: [N * H * W * Cout]f32 = undefined;
    var logits_ref: [classes]f32 = undefined;
    var probs_ref: [classes]f32 = undefined;

    const pad: isize = 1;
    // conv1
    for (0..N) |n0| {
        for (0..H) |oh| {
            for (0..W) |ow| {
                for (0..Cout) |co| {
                    var acc: f32 = b1_vals[co];
                    for (0..K) |kh| {
                        const ih_i: isize = @as(isize, @intCast(oh)) + @as(isize, @intCast(kh)) - pad;
                        if (ih_i < 0 or ih_i >= @as(isize, @intCast(H))) continue;
                        for (0..K) |kw| {
                            const iw_i: isize = @as(isize, @intCast(ow)) + @as(isize, @intCast(kw)) - pad;
                            if (iw_i < 0 or iw_i >= @as(isize, @intCast(W))) continue;
                            const ih: usize = @intCast(ih_i);
                            const iw: usize = @intCast(iw_i);
                            for (0..C) |ci| {
                                const x_idx: usize = (((n0 * H + ih) * W + iw) * C) + ci;
                                const w_idx: usize = (((kh * K + kw) * C + ci) * Cout) + co;
                                acc += x_vals[x_idx] * w1_vals[w_idx];
                            }
                        }
                    }
                    const out_idx: usize = (((n0 * H + oh) * W + ow) * Cout) + co;
                    y1_ref[out_idx] = acc;
                }
            }
        }
    }

    // relu
    for (0..y1_ref.len) |i| {
        const v: f32 = y1_ref[i];
        a1_ref[i] = if (v > 0.0) v else 0.0;
    }

    // conv2
    for (0..N) |n0| {
        for (0..H) |oh| {
            for (0..W) |ow| {
                for (0..Cout) |co| {
                    var acc: f32 = b2_vals[co];
                    for (0..K) |kh| {
                        const ih_i: isize = @as(isize, @intCast(oh)) + @as(isize, @intCast(kh)) - pad;
                        if (ih_i < 0 or ih_i >= @as(isize, @intCast(H))) continue;
                        for (0..K) |kw| {
                            const iw_i: isize = @as(isize, @intCast(ow)) + @as(isize, @intCast(kw)) - pad;
                            if (iw_i < 0 or iw_i >= @as(isize, @intCast(W))) continue;
                            const ih: usize = @intCast(ih_i);
                            const iw: usize = @intCast(iw_i);
                            for (0..C) |ci| {
                                const x_idx: usize = (((n0 * H + ih) * W + iw) * C) + ci;
                                const w_idx: usize = (((kh * K + kw) * C + ci) * Cout) + co;
                                acc += a1_ref[x_idx] * w2_vals[w_idx];
                            }
                        }
                    }
                    const out_idx: usize = (((n0 * H + oh) * W + ow) * Cout) + co;
                    y2_ref[out_idx] = acc;
                }
            }
        }
    }

    // residual add + relu
    for (0..y2_ref.len) |i| {
        const sum: f32 = y2_ref[i] + x_vals[i];
        y3_ref[i] = if (sum > 0.0) sum else 0.0;
    }

    // reduce mean over all elements (global average)
    var mean_ref: f32 = 0.0;
    for (0..(H * W * Cout)) |i| mean_ref += y3_ref[i];
    mean_ref /= @as(f32, @floatFromInt(H * W * Cout));

    // linear: logits = mean_ref @ Wᵀ + b, where W is [classes, 1]
    for (0..classes) |j| {
        var acc: f32 = fc_b_vals[j];
        // k==1
        acc += mean_ref * fc_w_vals[j];
        logits_ref[j] = acc;
    }

    // softmax (stable)
    var maxv: f32 = logits_ref[0];
    for (1..classes) |i| {
        if (logits_ref[i] > maxv) maxv = logits_ref[i];
    }
    var denom: f32 = 0.0;
    for (0..classes) |i| {
        const e: f32 = std.math.exp(logits_ref[i] - maxv);
        probs_ref[i] = e;
        denom += e;
    }
    for (0..classes) |i| probs_ref[i] /= denom;

    // API path.
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const x_t: api.Tensor = try ctx.from(&[_]usize{ N, H, W, C }, x_vals);
    const w1_t: api.Tensor = try ctx.from(&[_]usize{ K, K, C, Cout }, w1_vals);
    const b1_t: api.Tensor = try ctx.from(&[_]usize{Cout}, b1_vals);
    const w2_t: api.Tensor = try ctx.from(&[_]usize{ K, K, C, Cout }, w2_vals);
    const b2_t: api.Tensor = try ctx.from(&[_]usize{Cout}, b2_vals);
    const fc_w_t: api.Tensor = try ctx.from(&[_]usize{ classes, 1 }, fc_w_vals);
    const fc_b_t: api.Tensor = try ctx.from(&[_]usize{classes}, fc_b_vals);

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.param(x_t);

    // A residual conv block: relu(conv2(relu(conv1(x))) + x).
    const conv1: nn.Conv2D = .{ .weight = w1_t, .bias = b1_t, .pad_top = 1, .pad_bottom = 1, .pad_left = 1, .pad_right = 1, .name = "conv1" };
    const conv2: nn.Conv2D = .{ .weight = w2_t, .bias = b2_t, .pad_top = 1, .pad_bottom = 1, .pad_left = 1, .pad_right = 1, .name = "conv2" };
    const fc: nn.Linear = .{ .weight = fc_w_t, .bias = fc_b_t, .name = "fc" };

    const A1: api.TensorRef = try bld.relu(try conv1.forward(&bld, X));
    const Y: api.TensorRef = try bld.relu(try bld.add(try conv2.forward(&bld, A1), X));
    const Mean: api.TensorRef = try bld.reduce(.mean, Y);
    const Mean2: api.TensorRef = try bld.reshape(Mean, &[_]usize{ 1, 1 });
    const Logits: api.TensorRef = try fc.forward(&bld, Mean2);
    const Probs: api.TensorRef = try bld.softmax(Logits, -1);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Probs}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    var probs: [classes]f32 = undefined;
    try out_t.read(&probs);

    var sum: f32 = 0.0;
    for (probs, 0..) |p, i| {
        try std.testing.expect(std.math.isFinite(p));
        try std.testing.expect(p >= 0.0);
        sum += p;
        try std.testing.expectApproxEqAbs(probs_ref[i], p, 2e-3);
    }
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 2e-3);
}

test "api.nn: lstm cell (single step)" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    const batch: usize = 2;
    const input_size: usize = 3;
    const hidden: usize = 4;
    const gate_dim: usize = 4 * hidden;

    // Deterministic values.
    var x_vals: [batch * input_size]f32 = undefined;
    var h0_vals: [batch * hidden]f32 = undefined;
    var c0_vals: [batch * hidden]f32 = undefined;
    var w_ih_vals: [input_size * gate_dim]f32 = undefined;
    var w_hh_vals: [hidden * gate_dim]f32 = undefined;
    var b_ih_vals: [gate_dim]f32 = undefined;
    var b_hh_vals: [gate_dim]f32 = undefined;

    for (0..x_vals.len) |i| x_vals[i] = (@as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3))) * 0.1;
    for (0..h0_vals.len) |i| h0_vals[i] = (@as(f32, @floatFromInt(@as(i32, @intCast(i % 5)) - 2))) * 0.07;
    for (0..c0_vals.len) |i| c0_vals[i] = (@as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4))) * 0.05;
    for (0..w_ih_vals.len) |i| w_ih_vals[i] = (@as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5))) * 0.02;
    for (0..w_hh_vals.len) |i| w_hh_vals[i] = (@as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6))) * 0.015;
    for (0..b_ih_vals.len) |i| b_ih_vals[i] = (@as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3))) * 0.01;
    for (0..b_hh_vals.len) |i| b_hh_vals[i] = (@as(f32, @floatFromInt(@as(i32, @intCast(i % 5)) - 2))) * 0.008;

    // Reference implementation.
    var gates_ref: [batch * gate_dim]f32 = undefined;
    var i_ref: [batch * hidden]f32 = undefined;
    var f_ref: [batch * hidden]f32 = undefined;
    var g_ref: [batch * hidden]f32 = undefined;
    var o_ref: [batch * hidden]f32 = undefined;
    var c_ref: [batch * hidden]f32 = undefined;
    var h_ref: [batch * hidden]f32 = undefined;

    const sigmoid = struct {
        fn f(x: f32) f32 {
            return fast.sigmoidApproxF32(x);
        }
    }.f;

    // gates = x@w_ih + h0@w_hh + b_ih + b_hh
    for (0..batch) |b| {
        for (0..gate_dim) |j| {
            var acc: f32 = b_ih_vals[j] + b_hh_vals[j];
            for (0..input_size) |k| {
                acc += x_vals[b * input_size + k] * w_ih_vals[k * gate_dim + j];
            }
            for (0..hidden) |k| {
                acc += h0_vals[b * hidden + k] * w_hh_vals[k * gate_dim + j];
            }
            gates_ref[b * gate_dim + j] = acc;
        }
    }

    for (0..batch) |b| {
        for (0..hidden) |j| {
            const base: usize = b * gate_dim;
            i_ref[b * hidden + j] = sigmoid(gates_ref[base + 0 * hidden + j]);
            f_ref[b * hidden + j] = sigmoid(gates_ref[base + 1 * hidden + j]);
            g_ref[b * hidden + j] = fast.tanhApproxF32(gates_ref[base + 2 * hidden + j]);
            o_ref[b * hidden + j] = sigmoid(gates_ref[base + 3 * hidden + j]);
        }
    }

    for (0..batch) |b| {
        for (0..hidden) |j| {
            const idx: usize = b * hidden + j;
            const c_t: f32 = f_ref[idx] * c0_vals[idx] + i_ref[idx] * g_ref[idx];
            c_ref[idx] = c_t;
            h_ref[idx] = o_ref[idx] * fast.tanhApproxF32(c_t);
        }
    }

    // API path.
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const x_t: api.Tensor = try ctx.fromF32(&[_]usize{ batch, input_size }, x_vals[0..]);
    const h0_t: api.Tensor = try ctx.fromF32(&[_]usize{ batch, hidden }, h0_vals[0..]);
    const c0_t: api.Tensor = try ctx.fromF32(&[_]usize{ batch, hidden }, c0_vals[0..]);
    const w_ih_t: api.Tensor = try ctx.fromF32(&[_]usize{ input_size, gate_dim }, w_ih_vals[0..]);
    const w_hh_t: api.Tensor = try ctx.fromF32(&[_]usize{ hidden, gate_dim }, w_hh_vals[0..]);
    const b_ih_t: api.Tensor = try ctx.fromF32(&[_]usize{gate_dim}, b_ih_vals[0..]);
    const b_hh_t: api.Tensor = try ctx.fromF32(&[_]usize{gate_dim}, b_hh_vals[0..]);

    // Error path: wrong bias shape.
    const bad_bias: api.Tensor = try ctx.tensor(.f32, &[_]usize{gate_dim - 1});
    var tmp: [gate_dim - 1]f32 = @splat(0.0);
    try bad_bias.write(tmp[0..]);

    var bld_bad = api.Builder.init(&ctx);
    defer bld_bad.deinit();
    const bad_cell: nn.LSTMCell = .{ .weight_ih = w_ih_t, .weight_hh = w_hh_t, .bias_ih = b_ih_t, .bias_hh = bad_bias };
    const bx = try bld_bad.input(.f32, x_t.shape);
    const bh = try bld_bad.input(.f32, h0_t.shape);
    const bc = try bld_bad.input(.f32, c0_t.shape);
    try std.testing.expectError(error.ShapeMismatch, bad_cell.forward(&bld_bad, bx, bh, bc));

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.param(x_t);
    const H0: api.TensorRef = try bld.param(h0_t);
    const C0: api.TensorRef = try bld.param(c0_t);

    const cell: nn.LSTMCell = .{ .weight_ih = w_ih_t, .weight_hh = w_hh_t, .bias_ih = b_ih_t, .bias_hh = b_hh_t };
    const st: nn.LSTMState = try cell.forward(&bld, X, H0, C0);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{ st.h, st.c }, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    try session.run(&.{});
    const out_h_t: api.Tensor = try session.outputTensorAt(0);
    const out_c_t: api.Tensor = try session.outputTensorAt(1);
    try std.testing.expectEqualSlices(usize, &[_]usize{ batch, hidden }, out_h_t.getShape());
    try std.testing.expectEqualSlices(usize, &[_]usize{ batch, hidden }, out_c_t.getShape());

    var out_h: [batch * hidden]f32 = undefined;
    var out_c: [batch * hidden]f32 = undefined;
    try out_h_t.read(&out_h);
    try out_c_t.read(&out_c);

    for (0..out_h.len) |i| {
        try std.testing.expect(std.math.isFinite(out_h[i]));
        try std.testing.expect(std.math.isFinite(out_c[i]));
        try std.testing.expectApproxEqAbs(h_ref[i], out_h[i], 1e-5);
        try std.testing.expectApproxEqAbs(c_ref[i], out_c[i], 1e-5);
    }
}

fn refOneSidedDft(x: []const f32, out_re: []f32, out_im: []f32) void {
    const n: usize = x.len;
    const bins: usize = n / 2 + 1;
    const n_f: f64 = @floatFromInt(n);
    for (0..bins) |k| {
        var sr: f64 = 0;
        var si: f64 = 0;
        for (0..n) |m| {
            const ang: f64 = -2.0 * std.math.pi * @as(f64, @floatFromInt(k)) *
                @as(f64, @floatFromInt(m)) / n_f;
            sr += @as(f64, x[m]) * @cos(ang);
            si += @as(f64, x[m]) * @sin(ang);
        }
        out_re[k] = @floatCast(sr);
        out_im[k] = @floatCast(si);
    }
}

test "api: rfft matches one-sided DFT" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    const frames: usize = 2;
    const n_fft: usize = 8;
    const bins: usize = n_fft / 2 + 1;

    var x_vals: [frames * n_fft]f32 = undefined;
    for (0..x_vals.len) |i| {
        x_vals[i] = (@as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3))) * 0.3;
    }

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const x_t: api.Tensor = try ctx.fromF32(&[_]usize{ frames, n_fft }, x_vals[0..]);

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.param(x_t);
    const Out: api.TensorRef = try bld.rfft(X);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Out}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    try std.testing.expectEqualSlices(usize, &[_]usize{ frames, 2 * bins }, out_t.getShape());

    var out_vals: [frames * 2 * bins]f32 = undefined;
    try out_t.read(&out_vals);

    var ref_re: [bins]f32 = undefined;
    var ref_im: [bins]f32 = undefined;
    for (0..frames) |f| {
        refOneSidedDft(x_vals[f * n_fft ..][0..n_fft], ref_re[0..], ref_im[0..]);
        for (0..bins) |k| {
            try std.testing.expectApproxEqAbs(ref_re[k], out_vals[f * 2 * bins + k], 1e-3);
            try std.testing.expectApproxEqAbs(ref_im[k], out_vals[f * 2 * bins + k + bins], 1e-3);
        }
    }
}

fn refReflectIndex(i: i64, n: usize) usize {
    if (n <= 1) return 0;
    const period: i64 = 2 * (@as(i64, @intCast(n)) - 1);
    var m: i64 = @mod(i, period);
    const ni: i64 = @intCast(n);
    if (m >= ni) m = period - m;
    return @intCast(m);
}

test "api: stft with center reflect-padding matches reference" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    const n_fft: usize = 8;
    const hop: usize = 4;
    const samples: usize = 20;
    const bins: usize = n_fft / 2 + 1;
    const num_frames: usize = 1 + samples / hop; // center=true

    var sig_vals: [samples]f32 = undefined;
    for (0..samples) |i| sig_vals[i] = @sin(@as(f32, @floatFromInt(i)) * 0.37) + 0.1 * @as(f32, @floatFromInt(i % 3));
    var win_vals: [n_fft]f32 = undefined;
    for (0..n_fft) |i| win_vals[i] = 0.5 - 0.5 * @cos(2.0 * std.math.pi * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(n_fft)));

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const sig_t: api.Tensor = try ctx.fromF32(&[_]usize{ 1, samples }, sig_vals[0..]);
    const win_t: api.Tensor = try ctx.fromF32(&[_]usize{n_fft}, win_vals[0..]);

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const Sig: api.TensorRef = try bld.param(sig_t);
    const Win: api.TensorRef = try bld.param(win_t);
    const Out: api.TensorRef = try bld.stft(Sig, Win, n_fft, hop, true);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Out}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, num_frames, 2 * bins }, out_t.getShape());

    var out_vals: [num_frames * 2 * bins]f32 = undefined;
    try out_t.read(&out_vals);

    const pad: i64 = @intCast(n_fft / 2);
    var frame: [n_fft]f32 = undefined;
    var ref_re: [bins]f32 = undefined;
    var ref_im: [bins]f32 = undefined;
    for (0..num_frames) |t| {
        const origin: i64 = @as(i64, @intCast(t * hop)) - pad;
        for (0..n_fft) |j| {
            const idx: i64 = origin + @as(i64, @intCast(j));
            frame[j] = sig_vals[refReflectIndex(idx, samples)] * win_vals[j];
        }
        refOneSidedDft(frame[0..], ref_re[0..], ref_im[0..]);
        for (0..bins) |k| {
            try std.testing.expectApproxEqAbs(ref_re[k], out_vals[t * 2 * bins + k], 1e-3);
            try std.testing.expectApproxEqAbs(ref_im[k], out_vals[t * 2 * bins + k + bins], 1e-3);
        }
    }
}

test "api: stft frames + windows + rfft (no center)" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    const n_fft: usize = 8;
    const hop: usize = 4;
    const samples: usize = 16;
    const bins: usize = n_fft / 2 + 1;
    const num_frames: usize = 1 + (samples - n_fft) / hop; // = 3

    var sig_vals: [samples]f32 = undefined;
    for (0..samples) |i| sig_vals[i] = @sin(@as(f32, @floatFromInt(i)) * 0.5);
    var win_vals: [n_fft]f32 = undefined;
    for (0..n_fft) |i| win_vals[i] = 0.5 - 0.5 * @cos(2.0 * std.math.pi * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(n_fft)));

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const sig_t: api.Tensor = try ctx.fromF32(&[_]usize{ 1, samples }, sig_vals[0..]);
    const win_t: api.Tensor = try ctx.fromF32(&[_]usize{n_fft}, win_vals[0..]);

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const Sig: api.TensorRef = try bld.param(sig_t);
    const Win: api.TensorRef = try bld.param(win_t);
    const Out: api.TensorRef = try bld.stft(Sig, Win, n_fft, hop, false);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Out}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, num_frames, 2 * bins }, out_t.getShape());

    var out_vals: [num_frames * 2 * bins]f32 = undefined;
    try out_t.read(&out_vals);

    var frame: [n_fft]f32 = undefined;
    var ref_re: [bins]f32 = undefined;
    var ref_im: [bins]f32 = undefined;
    for (0..num_frames) |t| {
        for (0..n_fft) |j| frame[j] = sig_vals[t * hop + j] * win_vals[j];
        refOneSidedDft(frame[0..], ref_re[0..], ref_im[0..]);
        for (0..bins) |k| {
            try std.testing.expectApproxEqAbs(ref_re[k], out_vals[t * 2 * bins + k], 1e-3);
            try std.testing.expectApproxEqAbs(ref_im[k], out_vals[t * 2 * bins + k + bins], 1e-3);
        }
    }
}

test "api: exportModel + loadModel roundtrip executes without rebuilding architecture" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();

    const w_t: api.Tensor = try export_ctx.fromArray([2][3]f32{
        .{ 1.0, -2.0, 0.5 },
        .{ 3.0, 4.0, -1.5 },
    });

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const file = try createTestFile(tmp.dir, "weights.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    var bld = api.Builder.init(&export_ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "x");
    const W: api.TensorRef = try bld.param(w_t);
    const Y: api.TensorRef = try bld.matmul(X, W, 1.0);
    try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{
        .{ .name = "y", .tensor = Y },
    }, .{
        .metadata = &[_]api.ExportMetadata{
            .{ .key = "arch", .value = "roundtrip-test" },
        },
    });

    var load_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer load_ctx.deinit();

    var model = try load_ctx.loadModel(file, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    try std.testing.expectEqual(@as(usize, 1), model.inputNames().len);
    try std.testing.expectEqual(@as(usize, 1), model.outputNames().len);
    try std.testing.expectEqualStrings("x", model.inputNames()[0].name);
    try std.testing.expectEqualStrings("y", model.outputNames()[0].name);
    try std.testing.expectEqual(types.DType.f32, model.inputNames()[0].dtype);

    const x_t: api.Tensor = try load_ctx.fromArray([1][2]f32{.{ 2.0, -1.0 }});
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = x_t } }});

    const y_t: api.Tensor = try session.outputTensor("y");
    var y_vals: [3]f32 = undefined;
    try y_t.read(&y_vals);

    try std.testing.expectApproxEqAbs(@as(f32, -1.0), y_vals[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -8.0), y_vals[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), y_vals[2], 1e-6);
}

test "api: unbound recurrent state auto-initializes, carries across runs, and resets" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const file = try createTestFile(tmp.dir, "recurrent.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    // state_out = state_in + x ; state_out is aliased back to state_in so the
    // accumulator persists across runs.
    var bld = api.Builder.init(&export_ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "x");
    const StateIn: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "state_in");
    const StateOut: api.TensorRef = try bld.add(StateIn, X);

    try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{
        .{ .name = "state_out", .tensor = StateOut },
    }, .{
        .output_aliases = &[_]api.OutputAlias{
            .{ .input = StateIn, .output = StateOut },
        },
    });

    var load_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer load_ctx.deinit();

    var model = try load_ctx.loadModel(file, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    // Give only the real input; "state_in" is carried by the session.
    const x_t: api.Tensor = try load_ctx.fromArray([1][2]f32{.{ 1.0, 2.0 }});

    const expect = struct {
        var x: api.Tensor = undefined;
        fn run(m: *api.Session, e0: f32, e1: f32) !void {
            try m.run(&.{.{ .name = "x", .value = .{ .tensor = x } }});
            const out: api.Tensor = try m.outputTensor("state_out");
            var vals: [2]f32 = undefined;
            try out.read(&vals);
            try std.testing.expectApproxEqAbs(e0, vals[0], 1e-6);
            try std.testing.expectApproxEqAbs(e1, vals[1], 1e-6);
        }
    };

    expect.x = x_t;
    // Run 1: state auto-zeroed -> 0 + x.
    try expect.run(&session, 1.0, 2.0);
    // The state is its slot's bytes alone: what it started from is only a shape.
    const seed = session.values[model.findInputIndex("state_in").?];
    try std.testing.expect(!try session.store.tensorHasBacking(seed));
    // Run 2/3: state carried via the io-alias -> accumulates.
    try expect.run(&session, 2.0, 4.0);
    try expect.run(&session, 3.0, 6.0);

    // Reset clears the carried state; accumulation starts over.
    try session.resetState();
    try expect.run(&session, 1.0, 2.0);
    try expect.run(&session, 2.0, 4.0);
}

test "api: recurrent state carries across cache entries with different input shapes" {
    // Mirrors the prefill(seq=S) -> decode(seq=1) shape change of an LLM: a model
    // run at two different sequence lengths compiles two distinct cache entries.
    // The io-aliased accumulator must carry across them (shared model-level state).
    const allocator: std.mem.Allocator = std.testing.allocator;

    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const file = try createTestFile(tmp.dir, "recurrent_multishape.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    // state_out = sum_over_seq(x) + state_in ; state_out aliased back to state_in.
    // x has a symbolic seq dim, so different seq lengths -> different cache entries.
    var bld = api.Builder.init(&export_ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, 1, 2 }), "x");
    try bld.symbolicDim(X, 1, "S");
    const StateIn: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "state_in");
    const Summed: api.TensorRef = try bld.reduceAxis(.sum, X, 1); // [1, 2]
    const StateOut: api.TensorRef = try bld.add(Summed, StateIn);

    try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{
        .{ .name = "state_out", .tensor = StateOut },
    }, .{
        .output_aliases = &[_]api.OutputAlias{
            .{ .input = StateIn, .output = StateOut },
        },
    });

    var load_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer load_ctx.deinit();

    var model = try load_ctx.loadModel(file, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const readState = struct {
        var x: api.Tensor = undefined;
        fn go(m: *api.Session) ![2]f32 {
            try m.run(&.{.{ .name = "x", .value = .{ .tensor = x } }});
            const out: api.Tensor = try m.outputTensor("state_out");
            var vals: [2]f32 = undefined;
            try out.read(&vals);
            return vals;
        }
    };

    // Run 1: "prefill" seq=2, x = [[[1,1],[1,1]]] -> sum=[2,2], state 0 -> [2,2].
    const x2: api.Tensor = try load_ctx.fromArray([1][2][2]f32{.{ .{ 1.0, 1.0 }, .{ 1.0, 1.0 } }});
    readState.x = x2;
    {
        const v = try readState.go(&session);
        try std.testing.expectApproxEqAbs(@as(f32, 2.0), v[0], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 2.0), v[1], 1e-6);
    }

    // Run 2: "decode" seq=1 (a different cache entry), x=[[[1,1]]] -> sum=[1,1].
    // If state carries across the shape change, this accumulates onto [2,2] -> [3,3].
    const x1: api.Tensor = try load_ctx.fromArray([1][1][2]f32{.{.{ 1.0, 1.0 }}});
    readState.x = x1;
    {
        const v = try readState.go(&session);
        try std.testing.expectApproxEqAbs(@as(f32, 3.0), v[0], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 3.0), v[1], 1e-6);
    }
    // Run 3: same seq=1 entry -> [4,4].
    {
        const v = try readState.go(&session);
        try std.testing.expectApproxEqAbs(@as(f32, 4.0), v[0], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 4.0), v[1], 1e-6);
    }

    // Reset clears the shared state; accumulation restarts.
    try session.resetState();
    {
        const v = try readState.go(&session);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), v[0], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), v[1], 1e-6);
    }
}

test "api: growable state input grows on demand up to its bound" {
    // Grow-on-demand recurrent state: the cache is allocated small and the runtime
    // grows its slot as appends cross capacity, up to a caller-set ceiling. No
    // pre-allocation of the maximum.
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    // cache [1,1,T,1] starts at T=2; sequenceAppend writes `new` at cache[end].
    const Cache = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2, 1, 1 }), "cache");
    const New = try bld.name(try bld.input(.f32, &[_]usize{ 1, 1, 1, 1 }), "new");
    const End = try bld.name(try bld.input(.i32, &[_]usize{1}), "end");
    const Out = try bld.name(try bld.sequenceAppend(Cache, New, End), "cache_out");

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Out}, .{
        .output_aliases = &[_]api.OutputAlias{.{ .input = Cache, .output = Out }},
    });
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    // Initial capacity 2, double on demand, hard ceiling 8.
    try session.setStateInputPolicy("cache", .{ .growable = .{
        .initial_capacity_tokens = 2,
        .growth_numerator = 2,
        .growth_denominator = 1,
        .max_capacity_tokens = 8,
    } });

    const cache0 = try ctx.fromF32(&[_]usize{ 1, 2, 1, 1 }, &@as([2]f32, @splat(0)));
    try session.setState("cache", .{ .tensor = cache0 });

    // Append 1..5 at positions 0..4; capacity grows 2 -> 4 (at pos 2) -> 8 (at pos 4).
    var pos: i32 = 0;
    while (pos < 5) : (pos += 1) {
        const new_t = try ctx.fromArray([1][1][1][1]f32{.{.{.{@as(f32, @floatFromInt(pos + 1))}}}});
        const end_t = try ctx.fromArray([1]i32{pos});
        try session.run(&.{ .{ .name = "new", .value = .{ .tensor = new_t } }, .{ .name = "end", .value = .{ .tensor = end_t } } });
    }

    // The slot grew to capacity 8; the first five entries hold the appended values.
    const out = try session.outputTensorAt(0);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 8, 1, 1 }, out.getShape());
    var vals: [8]f32 = undefined;
    try out.read(&vals);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1, 2, 3, 4, 5, 0, 0, 0 }, &vals);

    // A step past the ceiling fails rather than growing without bound.
    const new_t = try ctx.fromArray([1][1][1][1]f32{.{.{.{99.0}}}});
    const end_over = try ctx.fromArray([1]i32{8});
    try std.testing.expectError(error.InvalidArgument, session.run(&.{ .{ .name = "new", .value = .{ .tensor = new_t } }, .{ .name = "end", .value = .{ .tensor = end_over } } }));
}

test "api: input roles auto-drive cache indices and positions (compile path)" {
    // Decode-style graph with role-declared control inputs: the caller binds ONLY
    // `tokens` per step; the runtime feeds cache_write_index / cache_visible_end /
    // positions from its tracked position and advances it per run.
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const table_t: api.Tensor = try ctx.fromArray([4][1]f32{ .{10}, .{20}, .{30}, .{40} });
    const Table = try bld.param(table_t);

    const Tokens = try bld.name(try bld.input(.i32, &[_]usize{ 1, 1 }), "tokens");
    const WriteIdx = try bld.name(try bld.input(.i32, &[_]usize{1}), "cache_write_index");
    const VisibleEnd = try bld.name(try bld.input(.i32, &[_]usize{1}), "cache_visible_end");
    const Positions = try bld.name(try bld.input(.i32, &[_]usize{ 1, 1 }), "positions");
    const Cache = try bld.name(try bld.input(.f32, &[_]usize{ 1, 4, 1, 1 }), "cache");

    const Emb = try bld.gather(Table, Tokens, 0, 0); // [1,1,1]
    const New4 = try bld.reshape(Emb, &[_]usize{ 1, 1, 1, 1 });
    const CacheOut = try bld.name(try bld.sequenceAppend(Cache, New4, WriteIdx), "next_cache");
    // `cache_visible_end` is consumed by no node in this toy graph; it is still a
    // public input the runtime must feed.
    const PosProbe = try bld.name(try bld.gather(Table, Positions, 0, 0), "pos_probe"); // table[position]

    var model = try ctx.compile(&bld, &[_]api.TensorRef{ CacheOut, PosProbe }, .{
        .output_aliases = &[_]api.OutputAlias{.{ .input = Cache, .output = CacheOut }},
        .input_roles = &[_]api.InputRoleDecl{
            .{ .input = Tokens, .kind = .tokens, .axis = 1 },
            .{ .input = WriteIdx, .kind = .cache_write_index },
            .{ .input = VisibleEnd, .kind = .cache_visible_end },
            .{ .input = Positions, .kind = .positions, .axis = 1 },
            .{ .input = Cache, .kind = .sequence_cache, .axis = 1 },
        },
    });
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const step = struct {
        fn run(m: *api.Session, c: *api.Context, token: i32) ![2]f32 {
            const tok_t = try c.fromArray([1][1]i32{.{token}});
            try m.run(&.{.{ .name = "tokens", .value = .{ .tensor = tok_t } }});
            var out: [2]f32 = undefined;
            var cache_vals: [4]f32 = undefined;
            const cache_out = try m.outputTensor("next_cache");
            try cache_out.read(&cache_vals);
            const probe = try m.outputTensor("pos_probe");
            var probe_val: [1]f32 = undefined;
            try probe.read(&probe_val);
            out[0] = cache_vals[3]; // untouched tail stays zero until position 3
            out[1] = probe_val[0];
            return out;
        }
    };

    try std.testing.expectEqual(@as(u64, 0), session.currentPosition());

    // Step 1: position 0 -> cache[0]=table[1]=20, pos_probe=table[0]=10.
    var r = try step.run(&session, &ctx, 1);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), r[1], 1e-6);
    try std.testing.expectEqual(@as(u64, 1), session.currentPosition());

    // Step 2: position 1 -> cache[1]=table[3]=40, pos_probe=table[1]=20.
    r = try step.run(&session, &ctx, 3);
    try std.testing.expectApproxEqAbs(@as(f32, 20.0), r[1], 1e-6);
    try std.testing.expectEqual(@as(u64, 2), session.currentPosition());

    {
        var cache_vals: [4]f32 = undefined;
        const cache_out = try session.outputTensor("next_cache");
        try cache_out.read(&cache_vals);
        try std.testing.expectEqualSlices(f32, &[_]f32{ 20, 40, 0, 0 }, &cache_vals);
    }

    // resetState rewinds the position and zeroes the carried cache.
    try session.resetState();
    try std.testing.expectEqual(@as(u64, 0), session.currentPosition());
    r = try step.run(&session, &ctx, 2);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), r[1], 1e-6); // position back to 0
    {
        var cache_vals: [4]f32 = undefined;
        const cache_out = try session.outputTensor("next_cache");
        try cache_out.read(&cache_vals);
        try std.testing.expectEqualSlices(f32, &[_]f32{ 30, 0, 0, 0 }, &cache_vals);
    }

    // A control input a run is given overrides its auto value (escape hatch);
    // the other control inputs stay auto-fed.
    const manual_idx = try ctx.fromArray([1]i32{3});
    {
        const tok_t = try ctx.fromArray([1][1]i32{.{0}});
        // appends at index 3 despite position 1
        try session.run(&.{ .{ .name = "tokens", .value = .{ .tensor = tok_t } }, .{ .name = "cache_write_index", .value = .{ .tensor = manual_idx } } });
    }
    {
        var cache_vals: [4]f32 = undefined;
        const cache_out = try session.outputTensor("next_cache");
        try cache_out.read(&cache_vals);
        try std.testing.expectEqualSlices(f32, &[_]f32{ 30, 0, 0, 10 }, &cache_vals);
    }
    // Position still advanced (documented); setPosition re-syncs.
    try std.testing.expectEqual(@as(u64, 2), session.currentPosition());
    session.setPosition(0);
    try std.testing.expectEqual(@as(u64, 0), session.currentPosition());
}

test "api: role-declared symbolic cache auto-sizes from LoadModelOptions.cache" {
    // Export a package whose cache capacity axis is a free symbol `G` with a
    // sequence_cache role, then load WITHOUT binding the cache: the runtime sizes
    // it from `cache.capacity_tokens` (fixed) or grows it on demand (growable).
    const allocator: std.mem.Allocator = std.testing.allocator;

    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try createTestFile(tmp.dir, "roles_cache.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    {
        const table_t: api.Tensor = try export_ctx.fromArray([4][1]f32{ .{10}, .{20}, .{30}, .{40} });

        var bld = api.Builder.init(&export_ctx);
        defer bld.deinit();

        const Table = try bld.param(table_t);
        const Tokens = try bld.name(try bld.input(.i32, &[_]usize{ 1, 1 }), "tokens");
        const WriteIdx = try bld.name(try bld.input(.i32, &[_]usize{1}), "cache_write_index");
        const Cache = try bld.name(try bld.input(.f32, &[_]usize{ 1, 4, 1, 1 }), "cache");
        try bld.symbolicDim(Cache, 1, "G");

        const Emb = try bld.gather(Table, Tokens, 0, 0); // [1,1,1]
        const New4 = try bld.reshape(Emb, &[_]usize{ 1, 1, 1, 1 });
        const CacheOut = try bld.name(try bld.sequenceAppend(Cache, New4, WriteIdx), "next_cache");

        try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{
            .{ .name = "next_cache", .tensor = CacheOut },
        }, .{
            .output_aliases = &[_]api.OutputAlias{.{ .input = Cache, .output = CacheOut }},
            .input_roles = &[_]api.InputRoleDecl{
                .{ .input = Tokens, .kind = .tokens, .axis = 1 },
                .{ .input = WriteIdx, .kind = .cache_write_index },
                .{ .input = Cache, .kind = .sequence_cache, .axis = 1, .capacity_symbol = "G", .allow_growable = true },
            },
        });
    }

    const drive = struct {
        fn steps(m: *api.Session, c: *api.Context, tokens: []const i32) !void {
            for (tokens) |tok| {
                const tok_t = try c.fromArray([1][1]i32{.{tok}});
                try m.run(&.{.{ .name = "tokens", .value = .{ .tensor = tok_t } }});
            }
        }
    };

    // (a) Fixed pre-allocation at capacity_tokens.
    {
        var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
        defer ctx.deinit();
        var model = try ctx.loadModel(file, .{ .cache = .{ .capacity_tokens = 6 } });
        defer model.deinit();
        var session = try model.createSession();
        defer session.deinit();

        try drive.steps(&session, &ctx, &[_]i32{ 1, 2, 3 });
        try std.testing.expectEqual(@as(u64, 3), session.currentPosition());

        const out = try session.outputTensor("next_cache");
        try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 6, 1, 1 }, out.getShape());
        var vals: [6]f32 = undefined;
        try out.read(&vals);
        try std.testing.expectEqualSlices(f32, &[_]f32{ 20, 30, 40, 0, 0, 0 }, &vals);
    }

    // (b) Growable: starts at 2 tokens, grows on demand, ceiling 6.
    {
        var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
        defer ctx.deinit();
        var model = try ctx.loadModel(file, .{ .cache = .{
            .capacity_tokens = 6,
            .growable = .{ .initial_capacity_tokens = 2, .growth_numerator = 2, .growth_denominator = 1 },
        } });
        defer model.deinit();
        var session = try model.createSession();
        defer session.deinit();

        try drive.steps(&session, &ctx, &[_]i32{ 1, 2, 3, 1 });

        // Appends at positions 0..3 grow the slot past 4 and no further than the
        // ceiling 6. The exact step is a perf heuristic (see `growSequenceCache`);
        // what this pins is that growth happened, stayed bounded, and kept the rows.
        const out = try session.outputTensor("next_cache");
        const shape = out.getShape();
        try std.testing.expectEqual(@as(usize, 4), shape.len);
        try std.testing.expect(shape[1] >= 4 and shape[1] <= 6);
        const vals = try allocator.alloc(f32, shape[1]);
        defer allocator.free(vals);
        try out.read(vals);
        try std.testing.expectEqualSlices(f32, &[_]f32{ 20, 30, 40, 20 }, vals[0..4]);
    }

    // (c) No cache options: the free symbol stays undetermined, matching the old
    // behavior — run() refuses, and binding the cache explicitly still works.
    {
        var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
        defer ctx.deinit();
        var model = try ctx.loadModel(file, .{});
        defer model.deinit();
        var session = try model.createSession();
        defer session.deinit();

        const tok_t = try ctx.fromArray([1][1]i32{.{1}});
        try std.testing.expectError(error.InvalidArgument, session.run(&.{.{ .name = "tokens", .value = .{ .tensor = tok_t } }}));

        const cache_t = try ctx.fromArray([1][3][1][1]f32{.{ .{.{0}}, .{.{0}}, .{.{0}} }});
        try session.setState("cache", .{ .tensor = cache_t });
        try session.run(&.{.{ .name = "tokens", .value = .{ .tensor = tok_t } }});
        const out = try session.outputTensor("next_cache");
        var vals: [3]f32 = undefined;
        try out.read(&vals);
        try std.testing.expectEqualSlices(f32, &[_]f32{ 20, 0, 0 }, &vals);
    }
}

test "api: rolling cache grows for a prefill wider than retained history" {
    const allocator = std.testing.allocator;
    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try createTestFile(tmp.dir, "rolling_prefill.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    {
        var bld = api.Builder.init(&export_ctx);
        defer bld.deinit();
        const Driver = try bld.name(try bld.input(.i32, &.{ 1, 5 }), "tokens");
        const Values = try bld.name(try bld.input(.f32, &.{ 1, 5, 1, 1 }), "values");
        const WriteIdx = try bld.name(try bld.input(.i32, &.{1}), "cache_write_index");
        const Cache = try bld.name(try bld.input(.f32, &.{ 1, 4, 1, 1 }), "cache");
        try bld.symbolicDim(Cache, 1, "L");
        const CacheOut = try bld.name(try bld.sequenceAppend(Cache, Values, WriteIdx), "next_cache");
        try export_ctx.exportModel(file, &bld, &.{.{ .name = "next_cache", .tensor = CacheOut }}, .{
            .output_aliases = &.{.{ .input = Cache, .output = CacheOut }},
            .input_roles = &.{
                .{ .input = Driver, .kind = .tokens, .axis = 1 },
                .{ .input = WriteIdx, .kind = .cache_write_index },
                .{ .input = Cache, .kind = .sequence_cache, .axis = 1, .capacity_symbol = "L", .retained_history_tokens = 3 },
            },
        });
    }

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();
    var model = try ctx.loadModel(file, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();
    const tokens = try ctx.fromArray([1][5]i32{.{ 0, 0, 0, 0, 0 }});
    const values = try ctx.fromArray([1][5][1][1]f32{.{ .{.{1}}, .{.{2}}, .{.{3}}, .{.{4}}, .{.{5}} }});
    try session.run(&.{ .{ .name = "tokens", .value = .{ .tensor = tokens } }, .{ .name = "values", .value = .{ .tensor = values } } });

    // Capacity has to cover the 5-row append; the exact step it lands on is a perf
    // heuristic, so this pins the rows rather than the ladder.
    const out = try session.outputTensor("next_cache");
    const shape = out.getShape();
    try std.testing.expectEqual(@as(usize, 4), shape.len);
    try std.testing.expect(shape[1] >= 5);
    const got = try allocator.alloc(f32, shape[1]);
    defer allocator.free(got);
    try out.read(got);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4, 5 }, got[0..5]);
    for (got[5..]) |v| try std.testing.expectEqual(@as(f32, 0), v);
}

test "api: compile io-alias gives auto-init + carry + reset (no export/load)" {
    // The unified Model from ctx.compile must support the same recurrent-state
    // ergonomics as a loaded model: unbound aliased state auto-zeros, carries across
    // runs, and resetState clears it — all in-process, no .aion round trip.
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "x");
    const StateIn: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "state_in");
    // Name the output so the io-alias can reference it; pass it as a bare TensorRef.
    const StateOut: api.TensorRef = try bld.name(try bld.add(StateIn, X), "state_out");

    var model = try ctx.compile(&bld, &[_]api.TensorRef{StateOut}, .{
        .output_aliases = &[_]api.OutputAlias{
            .{ .input = StateIn, .output = StateOut },
        },
    });
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const x_t: api.Tensor = try ctx.fromArray([1][2]f32{.{ 1.0, 2.0 }});
    // state_in is never given: the session carries it

    const expect = struct {
        var x: api.Tensor = undefined;
        fn run(m: *api.Session, e0: f32, e1: f32) !void {
            try m.run(&.{.{ .name = "x", .value = .{ .tensor = x } }});
            const out: api.Tensor = try m.outputTensor("state_out");
            var vals: [2]f32 = undefined;
            try out.read(&vals);
            try std.testing.expectApproxEqAbs(e0, vals[0], 1e-6);
            try std.testing.expectApproxEqAbs(e1, vals[1], 1e-6);
        }
    };

    expect.x = x_t;
    try expect.run(&session, 1.0, 2.0); // auto-zeroed state
    try expect.run(&session, 2.0, 4.0); // carried
    try expect.run(&session, 3.0, 6.0);
    try session.resetState();
    try expect.run(&session, 1.0, 2.0); // cleared
}

test "api: loadModel with auto_init_inputs=false errors on an unbound input" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();

    const w_t: api.Tensor = try export_ctx.fromArray([2][3]f32{
        .{ 1.0, -2.0, 0.5 },
        .{ 3.0, 4.0, -1.5 },
    });

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const file = try createTestFile(tmp.dir, "strict.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    var bld = api.Builder.init(&export_ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "x");
    const W: api.TensorRef = try bld.param(w_t);
    const Y: api.TensorRef = try bld.matmul(X, W, 1.0);
    try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{.{ .name = "y", .tensor = Y }}, .{});

    var load_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer load_ctx.deinit();

    var model = try load_ctx.loadModel(file, .{ .auto_init_inputs = false });
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    // "x" is never bound; strict mode must refuse to run.
    try std.testing.expectError(error.InvalidArgument, session.run(&.{}));
}

test "api: loadModel can swap initializers by debug name (overwrite + retarget)" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();

    // Weight W: [2,3]
    const w_t: api.Tensor = try export_ctx.fromArray([2][3]f32{
        .{ 1.0, 2.0, 3.0 },
        .{ 4.0, 5.0, 6.0 },
    });

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const file = try createTestFile(tmp.dir, "swap_init.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    var bld = api.Builder.init(&export_ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "x");
    const W0: api.TensorRef = try bld.param(w_t);
    const W: api.TensorRef = try bld.name(W0, "W");
    const Y: api.TensorRef = try bld.matmul(X, W, 1.0);

    try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{.{ .name = "y", .tensor = Y }}, .{});

    var load_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer load_ctx.deinit();

    var model = try load_ctx.loadModel(file, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    // Sanity: W must be present in the persisted debug-name table.
    try std.testing.expect(model.findValueByDebugName("W") != null);
    const init_t: api.Tensor = try model.initializerTensorByDebugName("W");
    try std.testing.expectEqual(types.DType.f32, init_t.getDType());
    try std.testing.expectEqualSlices(usize, &[_]usize{ 2, 3 }, init_t.getShape());

    const x_t: api.Tensor = try load_ctx.fromArray([1][2]f32{.{ 2.0, -1.0 }});
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = x_t } }});

    var y_vals: [3]f32 = undefined;
    {
        const y_t: api.Tensor = try session.outputTensor("y");
        try y_t.read(&y_vals);
    }

    // y = [2,-1] @ W => [ -2, -1, 0 ]
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), y_vals[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), y_vals[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), y_vals[2], 1e-6);

    // Overwrite initializer bytes in-place.
    const zero_w: api.Tensor = try load_ctx.fromArray([2][3]f32{
        .{ 0.0, 0.0, 0.0 },
        .{ 0.0, 0.0, 0.0 },
    });
    try model.overwriteInitializerByDebugName("W", zero_w);

    try session.run(&.{.{ .name = "x", .value = .{ .tensor = x_t } }});
    {
        const y_t: api.Tensor = try session.outputTensor("y");
        try y_t.read(&y_vals);
    }
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), y_vals[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), y_vals[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), y_vals[2], 1e-6);

    // Retarget initializer tensor-id to a new tensor (and patch cached programs).
    var ones_w: api.Tensor = try load_ctx.tensor(.f32, &[_]usize{ 2, 3 });
    var ones_vals: [6]f32 = @splat(1.0);
    try ones_w.write(ones_vals[0..]);
    try model.retargetInitializerByDebugName("W", ones_w);

    try session.run(&.{.{ .name = "x", .value = .{ .tensor = x_t } }});
    {
        const y_t: api.Tensor = try session.outputTensor("y");
        try y_t.read(&y_vals);
    }
    // [2,-1] @ ones => [1,1,1]
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), y_vals[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), y_vals[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), y_vals[2], 1e-6);
}

/// Pack a `[K, N]` f32 matmul-B weight to q8_0 (blocks along K, per column).
fn packQ8WeightKN(allocator: std.mem.Allocator, vals: []const f32, k: usize, n: usize) ![]u8 {
    const kb = k / 32;
    const buf = try allocator.alloc(u8, kb * n * 34);
    for (0..kb) |b| {
        for (0..n) |j| {
            var absmax: f32 = 0;
            for (0..32) |t| absmax = @max(absmax, @abs(vals[(b * 32 + t) * n + j]));
            const scale: f32 = if (absmax == 0) 1 else absmax / 127.0;
            const inv: f32 = if (absmax == 0) 0 else 1.0 / scale;
            const sf16: f16 = @floatCast(scale);
            const off = (b * n + j) * 34;
            std.mem.writeInt(u16, buf[off .. off + 2][0..2], @bitCast(sf16), .little);
            for (0..32) |t| {
                var q: i32 = @intFromFloat(@round(vals[(b * 32 + t) * n + j] * inv));
                q = @max(@as(i32, -128), @min(@as(i32, 127), q));
                buf[off + 2 + t] = @bitCast(@as(i8, @intCast(q)));
            }
        }
    }
    return buf;
}

test "api: weight-swap writes through a re-laid projection (in-place handle refused)" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    const K: usize = 64;
    const Nq: usize = 32;
    const Nk: usize = 32;
    const M: usize = 2;

    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();

    // Two q8_0 projections off a shared input — the compiler re-lays them at load.
    const qv = try allocator.alloc(f32, K * Nq);
    defer allocator.free(qv);
    for (qv, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.1;
    const kv = try allocator.alloc(f32, K * Nk);
    defer allocator.free(kv);
    for (kv, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.1;
    const q_packed = try packQ8WeightKN(allocator, qv, K, Nq);
    defer allocator.free(q_packed);
    const k_packed = try packQ8WeightKN(allocator, kv, K, Nk);
    defer allocator.free(k_packed);

    const wq = try export_ctx.fromPackedQuant(.q8_0, &[_]usize{ K, Nq }, 0, q_packed);
    const wk = try export_ctx.fromPackedQuant(.q8_0, &[_]usize{ K, Nk }, 0, k_packed);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try createTestFile(tmp.dir, "relaid_swap.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    var bld = api.Builder.init(&export_ctx);
    defer bld.deinit();
    const X = try bld.name(try bld.input(.f32, &[_]usize{ M, K }), "x");
    const Q = try bld.name(try bld.param(wq), "q");
    const Kp = try bld.name(try bld.param(wk), "k");
    const Oq = try bld.matmul(X, Q, 1.0);
    const Ok = try bld.matmul(X, Kp, 1.0);
    try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{
        .{ .name = "oq", .tensor = Oq },
        .{ .name = "ok", .tensor = Ok },
    }, .{});

    var load_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer load_ctx.deinit();
    var model = try load_ctx.loadModel(file, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const xv = try allocator.alloc(f32, M * K);
    defer allocator.free(xv);
    for (xv, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.05;
    const x_t = try load_ctx.fromF32(&[_]usize{ M, K }, xv);
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = x_t } }});

    var oq_before: [M * Nq]f32 = undefined;
    var ok_before: [M * Nk]f32 = undefined;
    {
        const t = try session.outputTensor("oq");
        try t.read(&oq_before);
    }
    {
        const t = try session.outputTensor("ok");
        try t.read(&ok_before);
    }
    // Sanity: q's output is meaningfully non-zero so the swap below is observable.
    var any_nonzero = false;
    for (oq_before) |v| {
        if (@abs(v) > 1e-3) any_nonzero = true;
    }
    try std.testing.expect(any_nonzero);

    // "q" lives in its re-laid weight: no standalone in-place handle...
    try std.testing.expectError(error.InvalidArgument, model.initializerTensorByDebugName("q"));

    // ...but its current value is still readable — materialized out of the re-laid
    // weight (the read counterpart of write-through). It must be non-zero here.
    const zero_packed = try allocator.alloc(u8, (K / 32) * Nq * 34);
    defer allocator.free(zero_packed);
    @memset(zero_packed, 0);
    const q_back = try allocator.alloc(u8, (K / 32) * Nq * 34);
    defer allocator.free(q_back);

    var scratch_q = try load_ctx.fromPackedQuant(.q8_0, &[_]usize{ K, Nq }, 0, zero_packed);
    try model.readInitializerByDebugName("q", scratch_q);
    try scratch_q.readPackedQuant(q_back);
    var q_back_nonzero = false;
    for (q_back) |b| {
        if (b != 0) q_back_nonzero = true;
    }
    try std.testing.expect(q_back_nonzero);

    // Swap "q" for an all-zero weight via write-through, then re-run.
    const zero_w = try load_ctx.fromPackedQuant(.q8_0, &[_]usize{ K, Nq }, 0, zero_packed);
    try model.overwriteInitializerByDebugName("q", zero_w);
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = x_t } }});

    var oq_after: [M * Nq]f32 = undefined;
    var ok_after: [M * Nk]f32 = undefined;
    {
        const t = try session.outputTensor("oq");
        try t.read(&oq_after);
    }
    {
        const t = try session.outputTensor("ok");
        try t.read(&ok_after);
    }
    // q's output collapses to zero (write-through landed in q's columns)...
    for (oq_after) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.0), v, 1e-6);
    // ...and k's output is untouched.
    for (ok_after, ok_before) |a, b| try std.testing.expectApproxEqAbs(b, a, 1e-6);

    // Read-back now reflects the swap: q materializes as all-zero.
    try model.readInitializerByDebugName("q", scratch_q);
    try scratch_q.readPackedQuant(q_back);
    for (q_back) |b| try std.testing.expectEqual(@as(u8, 0), b);
}

test "api: loadModel can switch a linear head (overwrite head.w + head.b)" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    // Export model with head0 params.
    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();

    const head0_w: api.Tensor = try export_ctx.fromArray([3][2]f32{
        .{ 1.0, 3.0 },
        .{ -2.0, 4.0 },
        .{ 0.5, -1.5 },
    });
    const head0_b: api.Tensor = try export_ctx.fromArray([3]f32{ 0.25, -0.5, 1.0 });

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const file = try createTestFile(tmp.dir, "switch_head.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    var bld = api.Builder.init(&export_ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "x");

    const head: nn.Linear = .{ .weight = head0_w, .bias = head0_b, .name = "head" };

    const Y: api.TensorRef = try head.forward(&bld, X);
    try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{.{ .name = "y", .tensor = Y }}, .{});

    // Load and run with head0.
    var load_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer load_ctx.deinit();

    var model = try load_ctx.loadModel(file, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    try std.testing.expect(model.findValueByDebugName("head/weight") != null);
    try std.testing.expect(model.findValueByDebugName("head/bias") != null);

    const x_t: api.Tensor = try load_ctx.fromArray([1][2]f32{.{ 2.0, -1.0 }});
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = x_t } }});
    try std.testing.expectEqual(@as(usize, 1), model.planCacheStats().entries);

    var y_vals: [3]f32 = undefined;
    {
        const y_t: api.Tensor = try session.outputTensor("y");
        try y_t.read(&y_vals);
    }

    // [2, -1] @ head0_wᵀ + head0_b => [-0.75, -8.5, 3.5]
    try std.testing.expectApproxEqAbs(@as(f32, -0.75), y_vals[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -8.5), y_vals[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.5), y_vals[2], 1e-6);

    // Switch to head1 by overwriting both initializers.
    const head1_w: api.Tensor = try load_ctx.fromArray([3][2]f32{
        .{ 0.5, 2.0 },
        .{ 1.0, -0.5 },
        .{ -1.0, 0.25 },
    });
    const head1_b: api.Tensor = try load_ctx.fromArray([3]f32{ -1.0, 0.0, 0.5 });

    try model.overwriteInitializerByDebugName("head/weight", head1_w);
    try model.overwriteInitializerByDebugName("head/bias", head1_b);

    try session.run(&.{.{ .name = "x", .value = .{ .tensor = x_t } }});
    try std.testing.expectEqual(@as(usize, 1), model.planCacheStats().entries);

    {
        const y_t: api.Tensor = try session.outputTensor("y");
        try y_t.read(&y_vals);
    }

    // [2, -1] @ head1_wᵀ + head1_b => [-2, 2.5, -1.75]
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), y_vals[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), y_vals[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -1.75), y_vals[2], 1e-6);
}

test "api: loadWeights lets you load a backbone and attach different heads" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    // Export a small "backbone" package containing only backbone weights.
    // We'll then load only its weights and attach different heads in Zig.
    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();

    const bb_w: api.Tensor = try export_ctx.fromArray([4][2]f32{
        .{ 1.0, -2.0 },
        .{ 0.5, 1.0 },
        .{ -1.0, 0.25 },
        .{ 2.0, -0.5 },
    });
    const bb_b: api.Tensor = try export_ctx.fromArray([4]f32{ 0.1, -0.2, 0.3, 0.0 });

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const file = try createTestFile(tmp.dir, "backbone_only.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    {
        var bld = api.Builder.init(&export_ctx);
        defer bld.deinit();

        const X: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "x");
        const bb: nn.Linear = .{ .weight = bb_w, .bias = bb_b, .name = "backbone" };

        const Hidden: api.TensorRef = try bb.forward(&bld, X);
        try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{.{ .name = "hidden", .tensor = Hidden }}, .{});
    }

    // Load *only* weights from that package.
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var weights = try ctx.loadWeights(file, .{});
    defer weights.deinit();

    const bb_w_loaded: api.Tensor = try weights.initializerTensorByDebugName("backbone/weight");
    const bb_b_loaded: api.Tensor = try weights.initializerTensorByDebugName("backbone/bias");

    // Shared input.
    const x_t: api.Tensor = try ctx.fromArray([1][2]f32{.{ 2.0, -1.0 }});

    // Reference hidden = x@W + b.
    const hidden_ref: [4]f32 = .{
        2.0 * 1.0 + (-1.0) * (-2.0) + 0.1,
        2.0 * 0.5 + (-1.0) * (1.0) + (-0.2),
        2.0 * (-1.0) + (-1.0) * (0.25) + 0.3,
        2.0 * (2.0) + (-1.0) * (-0.5) + 0.0,
    };

    // 1) Attach a classification head: hidden@Wc + bc (4 -> 3)
    const cls_w: api.Tensor = try ctx.fromArray([3][4]f32{
        .{ 1.0, 0.5, -2.0, 0.0 },
        .{ 0.0, 2.0, 1.0, -1.5 },
        .{ -1.0, 1.0, 0.25, 0.5 },
    });
    const cls_b: api.Tensor = try ctx.fromArray([3]f32{ 0.0, 0.1, -0.2 });

    var bld_cls = api.Builder.init(&ctx);
    defer bld_cls.deinit();
    const Xc: api.TensorRef = try bld_cls.name(try bld_cls.param(x_t), "x");
    const bb_cls: nn.Linear = .{ .weight = bb_w_loaded, .bias = bb_b_loaded, .name = "backbone" };
    const HiddenC: api.TensorRef = try bb_cls.forward(&bld_cls, Xc);
    const head_cls: nn.Linear = .{ .weight = cls_w, .bias = cls_b, .name = "classifier" };
    const LogitsC: api.TensorRef = try head_cls.forward(&bld_cls, HiddenC);

    var model_cls = try ctx.compile(&bld_cls, &[_]api.TensorRef{LogitsC}, .{});
    defer model_cls.deinit();
    var model_cls_session = try model_cls.createSession();
    defer model_cls_session.deinit();
    const out_cls_t: api.Tensor = try model_cls_session.runOutputTensor(&.{}, 0);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 3 }, out_cls_t.getShape());
    var out_cls: [3]f32 = undefined;
    try out_cls_t.read(&out_cls);

    const cls_ref: [3]f32 = .{
        hidden_ref[0] * 1.0 + hidden_ref[1] * 0.5 + hidden_ref[2] * (-2.0) + hidden_ref[3] * 0.0 + 0.0,
        hidden_ref[0] * 0.0 + hidden_ref[1] * 2.0 + hidden_ref[2] * 1.0 + hidden_ref[3] * (-1.5) + 0.1,
        hidden_ref[0] * (-1.0) + hidden_ref[1] * 1.0 + hidden_ref[2] * 0.25 + hidden_ref[3] * 0.5 + (-0.2),
    };
    for (0..3) |i| try std.testing.expectApproxEqAbs(cls_ref[i], out_cls[i], 1e-6);

    // 2) Attach a QA head: two separate linear projections (4 -> 2)
    const qa_w_s: api.Tensor = try ctx.fromArray([4][2]f32{
        .{ 1.0, 0.0 },
        .{ 0.0, 1.0 },
        .{ 0.5, -0.5 },
        .{ -1.0, 2.0 },
    });
    const qa_w_e: api.Tensor = try ctx.fromArray([4][2]f32{
        .{ -1.0, 0.25 },
        .{ 2.0, -0.5 },
        .{ 0.0, 1.0 },
        .{ 1.5, -1.0 },
    });

    var bld_qa = api.Builder.init(&ctx);
    defer bld_qa.deinit();
    const Xq: api.TensorRef = try bld_qa.name(try bld_qa.param(x_t), "x");
    const bb_qa: nn.Linear = .{ .weight = bb_w_loaded, .bias = bb_b_loaded, .name = "backbone" };
    const HiddenQ: api.TensorRef = try bb_qa.forward(&bld_qa, Xq);

    const Ws: api.TensorRef = try bld_qa.name(try bld_qa.param(qa_w_s), "head.qa.start.w");
    const We: api.TensorRef = try bld_qa.name(try bld_qa.param(qa_w_e), "head.qa.end.w");
    const Start: api.TensorRef = try bld_qa.matmul(HiddenQ, Ws, 1.0);
    const End: api.TensorRef = try bld_qa.matmul(HiddenQ, We, 1.0);

    var model_qa = try ctx.compile(&bld_qa, &[_]api.TensorRef{ Start, End }, .{});
    defer model_qa.deinit();
    var model_qa_session = try model_qa.createSession();
    defer model_qa_session.deinit();
    const out_s_t: api.Tensor = try model_qa_session.runOutputTensor(&.{}, 0);
    const out_e_t: api.Tensor = try model_qa_session.outputTensorAt(1);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 2 }, out_s_t.getShape());
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 2 }, out_e_t.getShape());

    var out_s: [2]f32 = undefined;
    var out_e: [2]f32 = undefined;
    try out_s_t.read(&out_s);
    try out_e_t.read(&out_e);

    const qa_s_ref: [2]f32 = .{
        hidden_ref[0] * 1.0 + hidden_ref[1] * 0.0 + hidden_ref[2] * 0.5 + hidden_ref[3] * (-1.0),
        hidden_ref[0] * 0.0 + hidden_ref[1] * 1.0 + hidden_ref[2] * (-0.5) + hidden_ref[3] * 2.0,
    };
    const qa_e_ref: [2]f32 = .{
        hidden_ref[0] * (-1.0) + hidden_ref[1] * 2.0 + hidden_ref[2] * 0.0 + hidden_ref[3] * 1.5,
        hidden_ref[0] * 0.25 + hidden_ref[1] * (-0.5) + hidden_ref[2] * 1.0 + hidden_ref[3] * (-1.0),
    };

    for (0..2) |i| try std.testing.expectApproxEqAbs(qa_s_ref[i], out_s[i], 1e-6);
    for (0..2) |i| try std.testing.expectApproxEqAbs(qa_e_ref[i], out_e[i], 1e-6);
}

test "api: loadModel output aliases keep recurrent state internal" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const file = try createTestFile(tmp.dir, "aliased_state.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    var bld = api.Builder.init(&export_ctx);
    defer bld.deinit();

    const X = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "x");
    const State = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "state");
    const Sum = try bld.add(X, State);
    const NextState = try bld.copy(Sum);

    try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{
        .{ .name = "y", .tensor = Sum },
        .{ .name = "next_state", .tensor = NextState },
    }, .{
        .output_aliases = &[_]api.OutputAlias{
            .{ .input = State, .output = NextState },
        },
    });

    var load_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer load_ctx.deinit();

    var model = try load_ctx.loadModel(file, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    try std.testing.expectEqual(@as(usize, 1), model.outputAliases().len);
    try std.testing.expectEqualStrings("state", model.outputAliases()[0].input_name);
    try std.testing.expectEqualStrings("next_state", model.outputAliases()[0].output_name);

    const x_t = try load_ctx.fromArray([1][2]f32{.{ 1.0, 2.0 }});
    const state_t = try load_ctx.fromArray([1][2]f32{.{ 0.0, 0.0 }});
    try session.setState("state", .{ .tensor = state_t });
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = x_t } }});

    try std.testing.expectEqual(@as(usize, 1), model.planCacheStats().entries);

    const next_state_t = try session.outputTensor("next_state");

    var state_vals: [2]f32 = undefined;
    try next_state_t.read(&state_vals);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), state_vals[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), state_vals[1], 1e-6);

    const y_t = try session.outputTensor("y");
    var y_vals: [2]f32 = undefined;
    try y_t.read(&y_vals);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), y_vals[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), y_vals[1], 1e-6);

    try session.run(&.{.{ .name = "x", .value = .{ .tensor = x_t } }});
    try std.testing.expectEqual(@as(usize, 1), model.planCacheStats().entries);
    const next_state_t_second = try session.outputTensor("next_state");
    try std.testing.expectEqual(next_state_t.id, next_state_t_second.id);
    try next_state_t_second.read(&state_vals);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), state_vals[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), state_vals[1], 1e-6);

    const replacement_state = try load_ctx.fromArray([1][2]f32{.{ 5.0, 6.0 }});
    try session.setState("state", .{ .tensor = replacement_state });
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = x_t } }});
    try std.testing.expectEqual(@as(usize, 1), model.planCacheStats().entries);

    const replaced_next_state = try session.outputTensor("next_state");
    try std.testing.expectEqual(next_state_t.id, replaced_next_state.id);
    try replaced_next_state.read(&state_vals);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), state_vals[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), state_vals[1], 1e-6);
}

test "api: exportModelPathAbsolute + loadModelPathAbsolute support symbolic shapes and cache reuse" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();

    const w_t: api.Tensor = try export_ctx.fromArray([3][2]f32{
        .{ 1.0, 2.0 },
        .{ 3.0, 4.0 },
        .{ 5.0, 6.0 },
    });

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const absolute_path: [:0]u8 = try tmp.parent_dir.realPathFileAlloc(std.testing.io, &tmp.sub_path, allocator);
    defer allocator.free(absolute_path);
    const absolute_file_path: []const u8 = try std.fs.path.join(allocator, &.{ absolute_path, "dynamic_model.aion" });
    defer allocator.free(absolute_file_path);

    var bld = api.Builder.init(&export_ctx);
    defer bld.deinit();

    const X0 = try bld.input(.f32, &[_]usize{ 1, 3 });
    const X = try bld.name(X0, "x");
    try bld.symbolicDim(X, 0, "batch");
    const W: api.TensorRef = try bld.param(w_t);
    const Y: api.TensorRef = try bld.matmul(X, W, 1.0);

    try export_ctx.exportModelPathAbsolute(absolute_file_path, &bld, &[_]api.NamedTensorRef{
        .{ .name = "y", .tensor = Y },
    }, .{});

    var load_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer load_ctx.deinit();

    var model = try load_ctx.loadModelPathAbsolute(absolute_file_path, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const x_first = try load_ctx.fromArray([2][3]f32{
        .{ 1.0, 0.0, 1.0 },
        .{ 0.5, -1.0, 2.0 },
    });
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = x_first } }});
    try std.testing.expectEqual(@as(usize, 1), model.planCacheStats().entries);

    const y_first = try session.outputTensor("y");
    try std.testing.expectEqualSlices(usize, &[_]usize{ 2, 2 }, y_first.getShape());
    var y_first_vals: [4]f32 = undefined;
    try y_first.read(&y_first_vals);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), y_first_vals[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), y_first_vals[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 7.5), y_first_vals[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 9.0), y_first_vals[3], 1e-6);

    const x_same_shape = try load_ctx.fromArray([2][3]f32{
        .{ 2.0, 1.0, 0.0 },
        .{ -1.0, 3.0, 0.5 },
    });
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = x_same_shape } }});
    try std.testing.expectEqual(@as(usize, 1), model.planCacheStats().entries);

    const x_new_shape = try load_ctx.fromArray([4][3]f32{
        .{ 1.0, 0.0, 0.0 },
        .{ 0.0, 1.0, 0.0 },
        .{ 0.0, 0.0, 1.0 },
        .{ 1.0, 1.0, 1.0 },
    });
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = x_new_shape } }});
    try std.testing.expectEqual(@as(usize, 2), model.planCacheStats().entries);

    const y_new = try session.outputTensor("y");
    try std.testing.expectEqualSlices(usize, &[_]usize{ 4, 2 }, y_new.getShape());
}

test "api: a named layer's op names persist in the package" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();

    const w_t: api.Tensor = try export_ctx.fromArray([3][2]f32{
        .{ 1.0, 3.0 },
        .{ -2.0, 4.0 },
        .{ 0.5, -1.5 },
    });

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const file = try createTestFile(tmp.dir, "infer_modules.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    var bld = api.Builder.init(&export_ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "x");
    const linear: nn.Linear = .{ .weight = w_t, .name = "proj" };
    const Y: api.TensorRef = try linear.forward(&bld, X);

    const want: []const u8 = bld.valueName(Y).?;
    try std.testing.expect(std.mem.startsWith(u8, want, "proj/matmul#"));

    // An output's value is named after the output, so export one made after it.
    try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{
        .{ .name = "y", .tensor = try bld.relu(Y) },
    }, .{});

    const bytes = try package_file.readAlloc(allocator, file);
    defer allocator.free(bytes);
    var pkg = try package_file.parse(allocator, bytes);
    defer pkg.deinit();

    var found: bool = false;
    for (pkg.debug_names) |entry| {
        if (entry.value == Y.value) {
            found = true;
            try std.testing.expectEqualStrings(want, entry.name);
        }
    }
    try std.testing.expect(found);
}

test "api: a package file is memory-mapped, not read into memory" {
    // std falls back to reading the whole file when mapping fails, which is correct
    // but silent (the log line is Debug-only). On Windows it failed on every load:
    // a file-backed section without SEC_COMMIT is rejected (INVALID_PARAMETER_6).
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try createTestFile(tmp.dir, "mapped.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const X = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "x");
    const W = try bld.param(try ctx.fromF32(&[_]usize{ 2, 2 }, &[_]f32{ 1, 0, 0, 1 }));
    try ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{
        .{ .name = "y", .tensor = try bld.matmul(X, W, 1.0) },
    }, .{});

    var map = try package_file.map(allocator, file);
    defer map.destroy(std.testing.io);
    try std.testing.expect(map.section != null);
}

test "api: explicit builder scope prefixes debug names" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const file = try createTestFile(tmp.dir, "infer_custom_module.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    var bld = api.Builder.init(&export_ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, 3 }), "x");
    const scope = try bld.beginScope("my.custom.module");
    defer bld.endScope(scope);
    const Y1: api.TensorRef = try bld.relu(X);
    const Y2: api.TensorRef = try bld.mul(Y1, Y1);

    try std.testing.expectEqualStrings("my.custom.module/relu#0", bld.valueName(Y1).?);
    try std.testing.expectEqualStrings("my.custom.module/mul#1", bld.valueName(Y2).?);

    try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{
        .{ .name = "y", .tensor = Y2 },
    }, .{});

    const bytes = try package_file.readAlloc(allocator, file);
    defer allocator.free(bytes);
    var pkg = try package_file.parse(allocator, bytes);
    defer pkg.deinit();

    // The output's value is named after the output; the value before it keeps
    // its scoped name.
    var found: usize = 0;
    for (pkg.debug_names) |entry| {
        if (entry.value == Y1.value) {
            found += 1;
            try std.testing.expectEqualStrings("my.custom.module/relu#0", entry.name);
        }
        if (entry.value == Y2.value) {
            found += 1;
            try std.testing.expectEqualStrings("y", entry.name);
        }
    }
    try std.testing.expectEqual(@as(usize, 2), found);
}

test "api: an explicit builder scope nests above a named layer's" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();

    const w_t: api.Tensor = try export_ctx.fromArray([3][2]f32{
        .{ 1.0, 3.0 },
        .{ -2.0, 4.0 },
        .{ 0.5, -1.5 },
    });

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const file = try createTestFile(tmp.dir, "custom_overrides_auto_module.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    var bld = api.Builder.init(&export_ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "x");
    const linear: nn.Linear = .{ .weight = w_t, .name = "proj" };

    const scope = try bld.beginScope("user.block");
    defer bld.endScope(scope);
    const Y: api.TensorRef = try linear.forward(&bld, X);

    // Scopes nest rather than the outer one suppressing the layer's own: the
    // layer stays identifiable inside the block it was used in.
    const want: []const u8 = bld.valueName(Y).?;
    try std.testing.expect(std.mem.startsWith(u8, want, "user.block/proj/matmul#"));
    try std.testing.expect(bld.hasParamNamed("user.block/proj/weight"));

    // An output's value is named after the output, so export one made after it.
    try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{
        .{ .name = "y", .tensor = try bld.relu(Y) },
    }, .{});

    const bytes = try package_file.readAlloc(allocator, file);
    defer allocator.free(bytes);
    var pkg = try package_file.parse(allocator, bytes);
    defer pkg.deinit();

    var found: bool = false;
    for (pkg.debug_names) |entry| {
        if (entry.value == Y.value) {
            found = true;
            try std.testing.expectEqualStrings(want, entry.name);
        }
    }
    try std.testing.expect(found);
}

test "api: matmul aligns operand ranks so a 2-D weight serves a 3-D activation" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    // [1, 2, 2] activation against a plain [2, 2] weight. The weight broadcasts
    // into the activation's batch dim rather than being reshaped to [1, 2, 2] —
    // the reshape every converter used to write by hand.
    const x_t: api.Tensor = try ctx.fromF32(&[_]usize{ 1, 2, 2 }, &[_]f32{ 1.0, 2.0, 3.0, 4.0 });
    const w_t: api.Tensor = try ctx.fromF32(&[_]usize{ 2, 2 }, &[_]f32{ 1.0, 0.0, 0.0, 1.0 });

    const X: api.TensorRef = try bld.param(x_t);
    const W: api.TensorRef = try bld.param(w_t);
    const Y: api.TensorRef = try bld.matmul(X, W, 1.0);

    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 2, 2 }, bld.knownShape(Y).?);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Y}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    var out: [4]f32 = undefined;
    try out_t.read(&out);
    // Identity weight, so the activation passes through unchanged.
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1.0, 2.0, 3.0, 4.0 }, &out);
}

test "api: a quantized 2-D weight serves a 3-D activation without reshaping" {
    // The shape a real transformer has, and the case rank-padding could not serve:
    // a quantized weight's packing does not survive a reshape, so the weight has to
    // reach the kernel exactly as bound. Broadcasting is what makes that possible.
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const k: usize = 64;
    const n: usize = 32;

    var w_vals: [k * n]f32 = undefined;
    for (&w_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.05;
    var x_vals: [2 * k]f32 = undefined;
    for (&x_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.1;

    const X: api.TensorRef = try bld.param(try ctx.fromF32(&[_]usize{ 1, 2, k }, &x_vals));
    const W: api.TensorRef = try bld.param(try ctx.fromF32Quantized(.q8_0, &[_]usize{ k, n }, 0, &w_vals));
    const Y: api.TensorRef = try bld.matmul(X, W, 1.0);

    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 2, n }, bld.knownShape(Y).?);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Y}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    var out: [2 * n]f32 = undefined;
    try out_t.read(&out);

    // Against a q8_0 reference computed from the same values, so a wrong block walk
    // over the broadcast weight cannot agree with itself.
    for (0..2) |row| {
        for (0..n) |col| {
            var acc: f32 = 0.0;
            for (0..k) |d| acc += x_vals[row * k + d] * w_vals[d * n + col];
            try std.testing.expectApproxEqAbs(acc, out[row * n + col], 0.05);
        }
    }
}

test "api: an authored q8_0 weight feeds the matmul at any rank" {
    // An authored weight takes the same layout as a loaded one. K/N are large enough
    // that the matmul's blocked paths run, not just its small-shape fallbacks.
    const allocator: std.mem.Allocator = std.testing.allocator;
    const K: usize = 4352;
    const N: usize = 1024;
    const S: usize = 4;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const w_vals: []f32 = try allocator.alloc(f32, K * N);
    defer allocator.free(w_vals);
    for (w_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.05;
    var x_vals: [S * K]f32 = undefined;
    for (&x_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.1;

    // Rank 2 `[K, N]` and rank 3 `[1, K, N]` are both legal matmul-B shapes.
    for ([_]usize{ 2, 3 }) |rank| {
        var bld = api.Builder.init(&ctx);
        defer bld.deinit();

        const w_shape: []const usize = if (rank == 2)
            &[_]usize{ K, N }
        else
            &[_]usize{ 1, K, N };
        const X: api.TensorRef = try bld.param(try ctx.fromF32(&[_]usize{ 1, S, K }, &x_vals));
        const W: api.TensorRef = try bld.param(try ctx.fromF32Quantized(.q8_0, w_shape, rank - 2, w_vals));
        const Y: api.TensorRef = try bld.matmul(X, W, 1.0);

        var model = try ctx.compile(&bld, &[_]api.TensorRef{Y}, .{});
        defer model.deinit();
        var session = try model.createSession();
        defer session.deinit();

        const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
        const out: []f32 = try allocator.alloc(f32, S * N);
        defer allocator.free(out);
        try out_t.read(out);

        for (0..S) |row| {
            for ([_]usize{ 0, N / 2, N - 1 }) |col| {
                var acc: f32 = 0.0;
                for (0..K) |d| acc += x_vals[row * K + d] * w_vals[d * N + col];
                try std.testing.expectApproxEqAbs(acc, out[row * N + col], 0.5);
            }
        }
    }
}

test "api: matmul still rejects a genuine inner-dim mismatch" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    // Rank alignment must not paper over a real shape error: K=2 vs K=3.
    const X: api.TensorRef = try bld.param(try ctx.fromF32(&[_]usize{ 1, 2, 2 }, &[_]f32{ 1, 2, 3, 4 }));
    const W: api.TensorRef = try bld.param(try ctx.fromF32(&[_]usize{ 3, 2 }, &[_]f32{ 1, 2, 3, 4, 5, 6 }));
    try std.testing.expectError(error.ShapeMismatch, bld.matmul(X, W, 1.0));
}

test "api: builder constants are cached and named independently of scope" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const z1: api.TensorRef = try bld.zeros(4);
    const o1: api.TensorRef = try bld.ones(4);
    const k1: api.TensorRef = try bld.constant(0.5);

    // Requested again from inside a scope: still the same value, and the name is
    // NOT scope-qualified — a shared constant belongs to no single layer.
    {
        const scope = try bld.beginScope("block");
        defer bld.endScope(scope);
        try std.testing.expectEqual(z1.value, (try bld.zeros(4)).value);
        try std.testing.expectEqual(o1.value, (try bld.ones(4)).value);
        try std.testing.expectEqual(k1.value, (try bld.constant(0.5)).value);
    }

    try std.testing.expectEqualStrings("const.zeros.4", bld.valueName(z1).?);
    try std.testing.expectEqualStrings("const.ones.4", bld.valueName(o1).?);

    // Distinct widths and distinct values get distinct constants.
    try std.testing.expect((try bld.zeros(8)).value != z1.value);
    try std.testing.expect((try bld.constant(0.25)).value != k1.value);
    try std.testing.expectError(error.InvalidArgument, bld.zeros(0));
}

test "api: scopes nest and restart op numbering" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.input(.f32, &[_]usize{ 1, 4 });
    try std.testing.expectEqualStrings("", bld.scopePath());

    var names: [4][]const u8 = undefined;
    for (0..2) |block_idx| {
        var block_buf: [16]u8 = undefined;
        const outer = try bld.beginScope(try std.fmt.bufPrint(&block_buf, "block{d}", .{block_idx}));
        defer bld.endScope(outer);
        for (0..2) |inner_idx| {
            var lin_buf: [16]u8 = undefined;
            const inner = try bld.beginScope(try std.fmt.bufPrint(&lin_buf, "lin{d}", .{inner_idx}));
            defer bld.endScope(inner);
            const y: api.TensorRef = try bld.relu(X);
            names[block_idx * 2 + inner_idx] = bld.valueName(y).?;
        }
    }

    // Op counters restart in each scope, so the blocks produce the same inner names
    // under their own path.
    try std.testing.expectEqualStrings("block0/lin0/relu#0", names[0]);
    try std.testing.expectEqualStrings("block0/lin1/relu#0", names[1]);
    try std.testing.expectEqualStrings("block1/lin0/relu#0", names[2]);
    try std.testing.expectEqualStrings("block1/lin1/relu#0", names[3]);

    // Every scope closed, so the path is empty again and root numbering resumes.
    try std.testing.expect(!bld.hasActiveScope());
    try std.testing.expectEqualStrings("", bld.scopePath());
    const z: api.TensorRef = try bld.relu(X);
    try std.testing.expectEqualStrings("relu#0", bld.valueName(z).?);
}

test "api: paramNamed gives params a semantic, scope-qualified debug name" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();

    const w_t: api.Tensor = try export_ctx.fromArray([2][3]f32{
        .{ 1.0, -2.0, 0.5 },
        .{ 3.0, 4.0, -1.5 },
    });
    const b_t: api.Tensor = try export_ctx.fromArray([3]f32{ 0.25, -0.5, 1.0 });

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try createTestFile(tmp.dir, "param_named.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    var bld = api.Builder.init(&export_ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "x");

    var W: api.TensorRef = undefined;
    var B: api.TensorRef = undefined;
    var MM: api.TensorRef = undefined;
    var Y: api.TensorRef = undefined;
    {
        const outer = try bld.beginScope("layers.3");
        defer bld.endScope(outer);
        const inner = try bld.beginScope("q_proj");
        defer bld.endScope(inner);

        W = try bld.paramNamed(w_t, "weight", .{});
        B = try bld.paramNamed(b_t, "bias", .{});
        MM = try bld.matmul(X, W, 1.0);
        Y = try bld.add(MM, B);
    }

    try std.testing.expectEqualStrings("layers.3/q_proj/weight", bld.valueName(W).?);
    try std.testing.expectEqualStrings("layers.3/q_proj/bias", bld.valueName(B).?);
    // Params must not consume op indices: the matmul is still #0 even though two
    // params were bound before it.
    try std.testing.expectEqualStrings("layers.3/q_proj/matmul#0", bld.valueName(MM).?);
    try std.testing.expectEqualStrings("layers.3/q_proj/add#1", bld.valueName(Y).?);

    // An empty name is rejected rather than silently producing a trailing slash.
    try std.testing.expectError(error.InvalidArgument, bld.paramNamed(b_t, "", .{}));

    // The semantic names persist into the package, which is what makes
    // swap-by-debug-name usable.
    try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{.{ .name = "y", .tensor = Y }}, .{});
    const bytes = try package_file.readAlloc(allocator, file);
    defer allocator.free(bytes);
    var pkg = try package_file.parse(allocator, bytes);
    defer pkg.deinit();

    var saw_w: bool = false;
    var saw_b: bool = false;
    for (pkg.debug_names) |entry| {
        if (std.mem.eql(u8, entry.name, "layers.3/q_proj/weight")) saw_w = true;
        if (std.mem.eql(u8, entry.name, "layers.3/q_proj/bias")) saw_b = true;
    }
    try std.testing.expect(saw_w);
    try std.testing.expect(saw_b);
}

test "api: builder.param auto-generates persisted debug names" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();

    const w_t: api.Tensor = try export_ctx.fromArray([2][3]f32{
        .{ 1.0, 2.0, 3.0 },
        .{ 4.0, 5.0, 6.0 },
    });

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const file = try createTestFile(tmp.dir, "param_names.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    var bld = api.Builder.init(&export_ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "x");
    const W: api.TensorRef = try bld.param(w_t);

    const expected = try std.fmt.allocPrint(allocator, "param@{d}", .{W.value});
    defer allocator.free(expected);
    try std.testing.expect(bld.valueName(W) != null);
    try std.testing.expectEqualStrings(expected, bld.valueName(W).?);

    const Y: api.TensorRef = try bld.matmul(X, W, 1.0);
    try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{.{ .name = "y", .tensor = Y }}, .{});

    const bytes = try package_file.readAlloc(allocator, file);
    defer allocator.free(bytes);
    var pkg = try package_file.parse(allocator, bytes);
    defer pkg.deinit();

    var found: bool = false;
    for (pkg.debug_names) |entry| {
        if (entry.value == W.value) {
            found = true;
            try std.testing.expectEqualStrings(expected, entry.name);
        }
    }
    try std.testing.expect(found);
}

/// `cache`'s current contents, read through the store (its shape may have grown).
fn expectCacheHolds(ctx: *api.Context, cache: api.Tensor, want: []const f32) !void {
    const t = try ctx.store.getConst(cache.id);
    const now: api.Tensor = .{ .store = &ctx.store, .id = cache.id, .dtype = t.dtype, .shape = t.shape };
    var buf: [16]f32 = undefined;
    try now.read(buf[0..want.len]);
    try std.testing.expectEqualSlices(f32, want, buf[0..want.len]);
}

test "api: sequenceAppend mutates cache in-place" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const cache_t: api.Tensor = try ctx.fromF32(&[_]usize{ 1, 4, 1, 2 }, &[_]f32{ 0, 1, 2, 3, 4, 5, 6, 7 });
    const new_t: api.Tensor = try ctx.fromF32(&[_]usize{ 1, 2, 1, 2 }, &[_]f32{ 50, 51, 60, 61 });
    const end_t: api.Tensor = try ctx.fromArray([1]i32{1});

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const Cache: api.TensorRef = try bld.param(cache_t);
    const New: api.TensorRef = try bld.param(new_t);
    const End: api.TensorRef = try bld.param(end_t);
    const Out: api.TensorRef = try bld.sequenceAppend(Cache, New, End);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Out}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 4, 1, 2 }, out_t.getShape());

    var out_vals: [8]f32 = undefined;
    try out_t.read(&out_vals);
    try std.testing.expectEqualSlices(f32, &[_]f32{
        0.0,
        1.0,
        50.0,
        51.0,
        60.0,
        61.0,
        6.0,
        7.0,
    }, out_vals[0..]);
    // In place: the cache parameter itself now holds what the output reports.
    try expectCacheHolds(&ctx, cache_t, out_vals[0..]);
}

test "api: sequenceAppend rolling policy wraps" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{
        .thread_count = 1,
        .cache_config = .{ .ram_budget_bytes = 1 << 20 },
    });
    defer ctx.deinit();

    const cache_t: api.Tensor = try ctx.fromF32(&[_]usize{ 1, 4, 1, 1 }, &[_]f32{ 0, 1, 2, 3 });
    const new_t: api.Tensor = try ctx.fromF32(&[_]usize{ 1, 2, 1, 1 }, &[_]f32{ 90, 91 });
    const end_t: api.Tensor = try ctx.fromArray([1]i32{3});
    try ctx.setTensorSequenceCachePolicy(cache_t, .{ .rolling = .{ .history_tokens = 4 } });

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const Cache: api.TensorRef = try bld.param(cache_t);
    const New: api.TensorRef = try bld.param(new_t);
    const End: api.TensorRef = try bld.param(end_t);
    const Out: api.TensorRef = try bld.sequenceAppend(Cache, New, End);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Out}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);

    var out_vals: [4]f32 = undefined;
    try out_t.read(&out_vals);
    try std.testing.expectEqualSlices(f32, &[_]f32{
        91.0,
        1.0,
        2.0,
        90.0,
    }, out_vals[0..]);
    // In place: the cache parameter itself now holds what the output reports.
    try expectCacheHolds(&ctx, cache_t, out_vals[0..]);
}

test "api: sequenceAppend growable policy expands physical capacity" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{
        .thread_count = 1,
        .cache_config = .{ .ram_budget_bytes = 1 << 20 },
    });
    defer ctx.deinit();

    const cache_t: api.Tensor = try ctx.fromF32(&[_]usize{ 1, 4, 1, 1 }, &[_]f32{ 0, 1, 2, 3 });
    const new_t: api.Tensor = try ctx.fromF32(&[_]usize{ 1, 2, 1, 1 }, &[_]f32{ 90, 91 });
    const end_t: api.Tensor = try ctx.fromArray([1]i32{5});

    try ctx.setTensorSequenceCachePolicy(cache_t, .{ .growable = .{ .initial_capacity_tokens = 2, .growth_numerator = 2, .growth_denominator = 1 } });

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const Cache: api.TensorRef = try bld.param(cache_t);
    const New: api.TensorRef = try bld.param(new_t);
    const End: api.TensorRef = try bld.param(end_t);
    const Out: api.TensorRef = try bld.sequenceAppend(Cache, New, End);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Out}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 8, 1, 1 }, out_t.getShape());

    var out_vals: [8]f32 = undefined;
    try out_t.read(&out_vals);
    try std.testing.expectEqualSlices(f32, &[_]f32{
        0.0,
        1.0,
        2.0,
        3.0,
        0.0,
        90.0,
        91.0,
        0.0,
    }, out_vals[0..]);
    // In place: the cache parameter itself now holds what the output reports.
    try expectCacheHolds(&ctx, cache_t, out_vals[0..]);
}

test "api: attention matches deterministic windowed-causal averages" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    // Shapes:
    // q:       [B=1, Lq=2, Hq=4, Dk=2]
    // k_cache: [B=1, T=6, Hkv=2, Dk=2]
    // v_cache: [B=1, T=6, Hkv=2, Dv=1]
    // positions: [1,2], end_index: [1]
    var q_vals: [1 * 2 * 4 * 2]f32 = @splat(0.0);
    var k_vals: [1 * 2 * 6 * 2]f32 = @splat(0.0);
    var v_vals: [1 * 2 * 6 * 1]f32 = @splat(0.0);

    // kv-head 0 tokens => [1,2,3,4,5,6]
    // kv-head 1 tokens => [10,20,30,40,50,60]
    for (0..6) |t| {
        v_vals[t * 2] = @as(f32, @floatFromInt(@as(i32, @intCast(t + 1))));
        v_vals[t * 2 + 1] = @as(f32, @floatFromInt(@as(i32, @intCast((t + 1) * 10))));
    }

    const pos_t: api.Tensor = try ctx.fromArray([1][2]i32{.{ 4, 5 }});
    const end_t: api.Tensor = try ctx.fromArray([1]i32{6});
    const q_t: api.Tensor = try ctx.fromF32(&[_]usize{ 1, 2, 4, 2 }, q_vals[0..]);
    const k_t: api.Tensor = try ctx.fromF32(&[_]usize{ 1, 6, 2, 2 }, k_vals[0..]);
    const v_t: api.Tensor = try ctx.fromF32(&[_]usize{ 1, 6, 2, 1 }, v_vals[0..]);

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const Q: api.TensorRef = try bld.param(q_t);
    const K: api.TensorRef = try bld.param(k_t);
    const V: api.TensorRef = try bld.param(v_t);
    const Pos: api.TensorRef = try bld.param(pos_t);
    const End: api.TensorRef = try bld.param(end_t);

    const Out: api.TensorRef = try bld.attention(
        Q,
        K,
        V,
        .{ .query_positions = Pos, .kv_lengths = End },
        1.0,
        .sliding(2, 0),
        0.0,
    );

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Out}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 2, 4, 1 }, out_t.getShape());

    var out_vals: [1 * 2 * 4 * 1]f32 = undefined;
    try out_t.read(&out_vals);

    // With q/k all zeros, softmax is uniform over valid window.
    // l=0 (q_pos=4): t in [2,3,4]
    // l=1 (q_pos=5): t in [3,4,5]
    // hq 0,1 -> kv 0 ; hq 2,3 -> kv 1
    const expected: [8]f32 = .{
        4.0,
        4.0,
        40.0,
        40.0,
        5.0,
        5.0,
        50.0,
        50.0,
    };
    for (out_vals, expected) |got, want| {
        try std.testing.expect(std.math.isFinite(got));
        try std.testing.expectApproxEqAbs(want, got, 1e-6);
    }
}

test "api: attention validates H_q % H_kv == 0" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var q_vals: [1 * 1 * 3 * 2]f32 = @splat(0.0);
    var k_vals: [1 * 2 * 4 * 2]f32 = @splat(0.0);
    var v_vals: [1 * 2 * 4 * 1]f32 = @splat(0.0);

    const q_t: api.Tensor = try ctx.fromF32(&[_]usize{ 1, 1, 3, 2 }, q_vals[0..]);
    const k_t: api.Tensor = try ctx.fromF32(&[_]usize{ 1, 4, 2, 2 }, k_vals[0..]);
    const v_t: api.Tensor = try ctx.fromF32(&[_]usize{ 1, 4, 2, 1 }, v_vals[0..]);
    const pos_t: api.Tensor = try ctx.fromArray([1][1]i32{.{0}});
    const end_t: api.Tensor = try ctx.fromArray([1]i32{1});

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const Q: api.TensorRef = try bld.param(q_t);
    const K: api.TensorRef = try bld.param(k_t);
    const V: api.TensorRef = try bld.param(v_t);
    const Pos: api.TensorRef = try bld.param(pos_t);
    const End: api.TensorRef = try bld.param(end_t);

    // H_q (3) % H_kv (2) != 0: eager per-op inference rejects this at the op call.
    try std.testing.expectError(error.ShapeMismatch, bld.attention(Q, K, V, .{ .query_positions = Pos, .kv_lengths = End }, 1.0, .causal, 0.0));
}

/// Dequantize a `[K, N]` q8_0 weight packed by `packQ8WeightKN` back to f32.
/// `a` as the CPU's q8 matmul sees it: quantized to int8 per 32-element K block
/// and back. Both operands of a q8 matmul are quantized once a weight is re-laid
/// (`opt/weight_layout.zig`), so a reference that keeps A exact is
/// measuring the quantizer, not the matmul.
fn quantizeRoundTripRows(allocator: std.mem.Allocator, a: []const f32, rows: usize, cols: usize) ![]f32 {
    const out = try allocator.alloc(f32, rows * cols);
    for (0..rows) |r| {
        var b: usize = 0;
        while (b < cols / 32) : (b += 1) {
            const base = r * cols + b * 32;
            var amax: f32 = 0;
            for (0..32) |i| amax = @max(amax, @abs(a[base + i]));
            const scale: f32 = if (amax == 0) 0 else amax / 127.0;
            const inv: f32 = if (amax == 0) 0 else 127.0 / amax;
            for (0..32) |i| {
                const q = std.math.clamp(@round(a[base + i] * inv), -127.0, 127.0);
                out[base + i] = q * scale;
            }
        }
    }
    return out;
}

fn dequantQ8KN(allocator: std.mem.Allocator, packed_bytes: []const u8, k: usize, n: usize) ![]f32 {
    const kb = k / 32;
    const out = try allocator.alloc(f32, k * n);
    for (0..kb) |b| {
        for (0..n) |j| {
            const off = (b * n + j) * 34;
            const scale_bits = std.mem.readInt(u16, packed_bytes[off .. off + 2][0..2], .little);
            const scale: f32 = @floatCast(@as(f16, @bitCast(scale_bits)));
            for (0..32) |t| {
                const q: i8 = @bitCast(packed_bytes[off + 2 + t]);
                out[(b * 32 + t) * n + j] = @as(f32, @floatFromInt(q)) * scale;
            }
        }
    }
    return out;
}

// A loaded host weight is a view of the file mapping: no copy. Writing to it takes a
// private copy first, so the write lands in memory and never in the file.
test "api: loaded host weights are views of the mapping, copied on write" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();
    const w_t: api.Tensor = try export_ctx.fromArray([2][3]f32{
        .{ 1.0, -2.0, 0.5 },
        .{ 3.0, 4.0, -1.5 },
    });

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try createTestFile(tmp.dir, "mapped.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    var bld = api.Builder.init(&export_ctx);
    defer bld.deinit();
    const X: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "x");
    const W: api.TensorRef = try bld.name(try bld.param(w_t), "w");
    const Y: api.TensorRef = try bld.matmul(X, W, 1.0);
    try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{.{ .name = "y", .tensor = Y }}, .{});

    var load_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer load_ctx.deinit();

    const run = struct {
        fn f(ctx: *api.Context, session: *api.Session) ![3]f32 {
            const given_2 = try ctx.fromArray([1][2]f32{.{ 2.0, -1.0 }});
            try session.run(&.{.{ .name = "x", .value = .{ .tensor = given_2 } }});
            var out: [3]f32 = undefined;
            try (try session.outputTensor("y")).read(&out);
            return out;
        }
    }.f;

    {
        var model = try load_ctx.loadModel(file, .{});
        defer model.deinit();
        var session = try model.createSession();
        defer session.deinit();

        const w = try model.initializerTensorByDebugName("w");
        const meta = try load_ctx.store.getConst(w.tensorId());
        try std.testing.expect(meta.shared != null);
        try std.testing.expect(!meta.owns_data);
        try std.testing.expect(std.mem.isAligned(@intFromPtr(meta.data.ptr), 64));
        try std.testing.expectEqualSlices(f32, &[_]f32{ -1.0, -8.0, 2.5 }, &try run(&load_ctx, &session));

        try w.writeF32(&[_]f32{ 1, 0, 0, 0, 1, 0 });
        const after = try load_ctx.store.getConst(w.tensorId());
        try std.testing.expect(after.shared == null);
        try std.testing.expect(after.owns_data);
        try std.testing.expectEqualSlices(f32, &[_]f32{ 2.0, -1.0, 0.0 }, &try run(&load_ctx, &session));
    }

    // The file still holds the original weight.
    var again = try load_ctx.loadModel(file, .{});
    defer again.deinit();
    var again_session = try again.createSession();
    defer again_session.deinit();
    try std.testing.expectEqualSlices(f32, &[_]f32{ -1.0, -8.0, 2.5 }, &try run(&load_ctx, &again_session));
}

// A tensor letting go of mapped bytes hands their pages back to the OS
// (`SharedBytes.discard`); whatever still reads them faults them back in from the
// file, so nothing changes but residency. Weights span several pages here, so the
// discard really drops some.
test "api: pages a released mapped weight gives back still read correctly" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    const n: usize = 8192; // 32 KiB of f32 per weight
    const vals = try allocator.alloc(f32, n);
    defer allocator.free(vals);
    for (vals, 0..) |*v, i| v.* = @floatFromInt(i);

    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();
    var bld = api.Builder.init(&export_ctx);
    defer bld.deinit();
    const X = try bld.name(try bld.input(.f32, &[_]usize{n}), "x");
    const A = try bld.name(try bld.param(try export_ctx.fromF32(&[_]usize{n}, vals)), "a");
    const B = try bld.name(try bld.param(try export_ctx.fromF32(&[_]usize{n}, vals)), "b");
    const Y = try bld.add(try bld.add(X, A), B);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try createTestFile(tmp.dir, "discard.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);
    try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{.{ .name = "y", .tensor = Y }}, .{});

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();
    var model = try ctx.loadModel(file, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    // An export of weight `a` shares its mapped bytes; the weight then lets go of them
    // (a write copies it), which discards those pages while the export still reads them.
    const a = try model.initializerTensorByDebugName("a");
    const exported = try a.share();
    defer exported.release();
    try a.writeF32(vals);
    const seen: []align(1) const f32 = std.mem.bytesAsSlice(f32, exported.bytes);
    for (seen, vals) |got, want| try std.testing.expectEqual(want, got);

    // The neighbouring weight, and the model, are untouched.
    const x = try allocator.alloc(f32, n);
    defer allocator.free(x);
    @memset(x, 1);
    const given_3 = try ctx.fromF32(&[_]usize{n}, x);
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = given_3 } }});
    const y = try allocator.alloc(f32, n);
    defer allocator.free(y);
    try (try session.outputTensor("y")).read(y);
    for (y, vals) |got, v| try std.testing.expectEqual(1 + 2 * v, got);
}

test "api: a loaded model's weights go with it, except one something else holds" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();
    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const x = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "x");
    const w = try bld.name(try bld.param(try ctx.fromF32(&[_]usize{ 1, 2 }, &.{ 1, 2 })), "w");
    const b = try bld.name(try bld.param(try ctx.fromF32(&[_]usize{ 1, 2 }, &.{ 3, 4 })), "b");
    const y = try bld.add(try bld.mul(x, w), b);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try createTestFile(tmp.dir, "weights.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);
    try ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{.{ .name = "y", .tensor = y }}, .{});

    var model = try ctx.loadModel(file, .{});
    const model_w = try model.initializerTensorByDebugName("w");
    const model_b = try model.initializerTensorByDebugName("b");
    model_b.hold();
    model.deinit();
    try std.testing.expect(!try ctx.store.tensorHasBacking(model_w.id));
    var held: [2]f32 = undefined;
    try model_b.read(&held);
    try std.testing.expectEqualSlices(f32, &.{ 3, 4 }, &held);
    model_b.release();
    try std.testing.expect(!try ctx.store.tensorHasBacking(model_b.id));

    var weights = try ctx.loadWeights(file, .{});
    const loaded_w = try weights.initializerTensorByDebugName("w");
    try std.testing.expect(try ctx.store.tensorHasBacking(loaded_w.id));
    weights.deinit();
    try std.testing.expect(!try ctx.store.tensorHasBacking(loaded_w.id));
}

// What an export hands out: bytes that stay valid and unchanged while it is held,
// whatever the tensor does; a write then goes to a copy, and once the export is
// gone the tensor takes its buffer back without one.
test "api: shared bytes outlive tensor writes, and come back uncopied once released" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const t: api.Tensor = try ctx.fromArray([4]f32{ 1, 2, 3, 4 });
    defer t.release();
    const shared = try t.share();
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4 }, std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(shared.bytes))));

    // Held: the write lands in a private copy, the shared bytes keep the old values.
    try t.writeF32(&.{ 5, 6, 7, 8 });
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4 }, std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(shared.bytes))));
    var now: [4]f32 = undefined;
    try t.read(&now);
    try std.testing.expectEqualSlices(f32, &.{ 5, 6, 7, 8 }, &now);
    shared.release();

    // Released before the write: the tensor's own buffer comes back, not a copy.
    const again = try t.share();
    const ptr = again.bytes.ptr;
    again.release();
    try t.writeF32(&.{ 0, 0, 0, 1 });
    const meta = try ctx.store.getConst(t.tensorId());
    try std.testing.expect(meta.shared == null and meta.owns_data);
    try std.testing.expectEqual(ptr, meta.data.ptr);

    // Outliving the tensor: the last holder frees the bytes (the leak check sees it).
    const orphan = try ctx.fromArray([2]f32{ 9, 10 });
    const kept = try orphan.share();
    orphan.release();
    try std.testing.expectEqualSlices(f32, &.{ 9, 10 }, std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(kept.bytes))));
    kept.release();
}

// A borrow is the owner's memory, not a copy: its later writes show through, Aion's
// own writes go to a private copy, and the owner hears back exactly once, after
// the last holder (an export outliving the tensor included).
test "api: a borrowed buffer is used in place and handed back once" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const Owner = struct {
        // Offset by one element: aligned to f32, not to 64 bytes.
        storage: [5]f32 align(64) = .{ 0, 1, 2, 3, 4 },
        released: usize = 0,
        fn release(p: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(p.?));
            self.released += 1;
        }
    };
    var owner: Owner = .{};
    const bytes = std.mem.sliceAsBytes(owner.storage[1..5]);

    const t = try ctx.borrow(.f32, &.{ 2, 2 }, bytes, &owner, Owner.release);
    var got: [4]f32 = undefined;
    try t.read(&got);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4 }, &got);
    try std.testing.expectEqual(@as([*]const u8, bytes.ptr), (try ctx.store.getConst(t.tensorId())).data.ptr);

    // The owner's write shows through: nothing was copied.
    owner.storage[1] = 10;
    try t.read(&got);
    try std.testing.expectEqual(@as(f32, 10), got[0]);

    // An export shares the borrowed bytes and outlives the tensor.
    const exported = try t.share();
    try t.writeF32(&.{ 5, 6, 7, 8 }); // to a private copy: the owner's memory is untouched
    try std.testing.expectEqualSlices(f32, &.{ 10, 2, 3, 4 }, owner.storage[1..5]);
    t.release();
    try std.testing.expectEqual(@as(usize, 0), owner.released);
    exported.release();
    try std.testing.expectEqual(@as(usize, 1), owner.released);

    // Bytes that are not the tensor's exact length are refused, and ownership stays.
    try std.testing.expectError(error.InvalidArgument, ctx.borrow(.f32, &.{3}, bytes, &owner, Owner.release));
    try std.testing.expectEqual(@as(usize, 1), owner.released);
}

test "api: a shared model output is a snapshot of its run" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const x = try ctx.fromArray([3]f32{ 1, 2, 3 });
    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const X = try bld.param(x);
    var model = try ctx.compile(&bld, &[_]api.TensorRef{try bld.add(X, X)}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    try session.run(&.{});
    const first = try (try session.outputTensorAt(0)).share();
    defer first.release();

    try x.writeF32(&.{ 10, 20, 30 });
    try session.run(&.{});
    var second: [3]f32 = undefined;
    try (try session.outputTensorAt(0)).read(&second);
    try std.testing.expectEqualSlices(f32, &.{ 20, 40, 60 }, &second);
    try std.testing.expectEqualSlices(f32, &.{ 2, 4, 6 }, std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(first.bytes))));
}

test "api: zero clears a tensor, with or without host bytes yet" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();
    const t: api.Tensor = try ctx.fromArray([3]i32{ 4, -5, 6 });
    defer t.release();
    try t.zero();
    var out: [3]i32 = undefined;
    try t.read(&out);
    try std.testing.expectEqualSlices(i32, &.{ 0, 0, 0 }, &out);
}

// Synthetic replacement for the old opt-in real-checkpoint (Gemma) verification:
// a q8_0 weight exported + loaded must stay q8_0 at its packed byte size (not be
// silently dequantized/inflated), and the loaded model must execute to the same
// result as a reference dequant matmul.
test "api: export/load keeps q8_0 weights packed (dtype + byte size) and runs" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    const K: usize = 64;
    const N: usize = 32;
    const M: usize = 2;

    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();

    const wv = try allocator.alloc(f32, K * N);
    defer allocator.free(wv);
    for (wv, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) * 0.07;
    const w_packed = try packQ8WeightKN(allocator, wv, K, N);
    defer allocator.free(w_packed);

    var bias: [M * N]f32 = undefined;
    for (&bias, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 5)) - 2)) * 0.5;

    const wq = try export_ctx.fromPackedQuant(.q8_0, &[_]usize{ K, N }, 0, w_packed);
    const bf = try export_ctx.fromF32(&[_]usize{ M, N }, &bias);

    var bld = api.Builder.init(&export_ctx);
    defer bld.deinit();
    const X = try bld.name(try bld.input(.f32, &[_]usize{ M, K }), "x");
    const W = try bld.name(try bld.param(wq), "w");
    const B = try bld.name(try bld.param(bf), "bias");
    const Y = try bld.add(try bld.matmul(X, W, 1.0), B);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try createTestFile(tmp.dir, "q8_keep.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);
    try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{.{ .name = "y", .tensor = Y }}, .{});

    var load_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer load_ctx.deinit();
    var model = try load_ctx.loadModel(file, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    // Initializer-backed weights must keep their dtype AND their exact stored
    // byte size: q8_0 stays packed (34 B per 32-element block), f32 stays scalar.
    var q8_count: usize = 0;
    var f32_count: usize = 0;
    for (model.template.values, 0..) |value, idx| {
        if (value.source != .initializer) continue;
        const wt = try model.initializerTensorByValue(@intCast(idx));
        const meta = try load_ctx.store.getConst(wt.tensorId());
        switch (meta.dtype) {
            .q8_0 => {
                q8_count += 1;
                try std.testing.expectEqual((K / 32) * N * 34, meta.data.len);
            },
            .f32 => {
                f32_count += 1;
                try std.testing.expectEqual(M * N * @sizeOf(f32), meta.data.len);
            },
            else => return error.TestUnexpectedResult,
        }
    }
    try std.testing.expectEqual(@as(usize, 1), q8_count);
    try std.testing.expectEqual(@as(usize, 1), f32_count);

    // Execute and compare against a reference matmul over the dequantized weight.
    var xv: [M * K]f32 = undefined;
    for (&xv, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.05;
    const x_t = try load_ctx.fromF32(&[_]usize{ M, K }, &xv);
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = x_t } }});

    var got: [M * N]f32 = undefined;
    {
        const t = try session.outputTensor("y");
        try t.read(&got);
    }
    const w_deq = try dequantQ8KN(allocator, w_packed, K, N);
    defer allocator.free(w_deq);
    const x_deq = try quantizeRoundTripRows(allocator, &xv, M, K);
    defer allocator.free(x_deq);
    for (0..M) |m| {
        for (0..N) |j| {
            var acc: f32 = bias[m * N + j];
            for (0..K) |kk| acc += x_deq[m * K + kk] * w_deq[kk * N + j];
            try std.testing.expectApproxEqAbs(acc, got[m * N + j], 1e-3);
        }
    }
}

test "api: exportModel + loadModel roundtrip for If control-flow model" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();

    var bld = api.Builder.init(&export_ctx);
    defer bld.deinit();

    const cond_ref: api.TensorRef = try bld.name(try bld.input(.i32, &[_]usize{1}), "cond");
    const then_ref: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{1}), "then_v");
    const else_ref: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{1}), "else_v");

    const g = bld.innerGraph();
    try g.beginRegion();
    const then_region = try g.endRegion(&[_]u32{then_ref.value});
    try g.beginRegion();
    const else_region = try g.endRegion(&[_]u32{else_ref.value});
    const out_ref: api.TensorRef = .{ .value = try g.addIf(cond_ref.value, then_region, else_region) };

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try createTestFile(tmp.dir, "if_model.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);
    try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{.{ .name = "out", .tensor = out_ref }}, .{});

    var load_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer load_ctx.deinit();

    var model = try load_ctx.loadModel(file, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const cond_t: api.Tensor = try load_ctx.vector([_]i32{1});
    const then_t: api.Tensor = try load_ctx.vector([_]f32{42.0});
    const else_t: api.Tensor = try load_ctx.vector([_]f32{7.0});
    try session.run(&.{ .{ .name = "cond", .value = .{ .tensor = cond_t } }, .{ .name = "then_v", .value = .{ .tensor = then_t } }, .{ .name = "else_v", .value = .{ .tensor = else_t } } });

    var vals: [1]f32 = undefined;
    {
        const out_t: api.Tensor = try session.outputTensor("out");
        try out_t.read(&vals);
    }
    try std.testing.expectApproxEqAbs(@as(f32, 42.0), vals[0], 1e-6);

    const cond_zero: api.Tensor = try load_ctx.vector([_]i32{0});
    try session.run(&.{ .{ .name = "then_v", .value = .{ .tensor = then_t } }, .{ .name = "else_v", .value = .{ .tensor = else_t } }, .{ .name = "cond", .value = .{ .tensor = cond_zero } } });
    {
        const out_t: api.Tensor = try session.outputTensor("out");
        try out_t.read(&vals);
    }
    try std.testing.expectApproxEqAbs(@as(f32, 7.0), vals[0], 1e-6);
}

test "api: exportModel + loadModel roundtrip for Loop control-flow model" {
    const allocator: std.mem.Allocator = std.testing.allocator;

    var export_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer export_ctx.deinit();

    var bld = api.Builder.init(&export_ctx);
    defer bld.deinit();

    const carried_ref: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{1}), "carried");
    const inc_ref: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{1}), "inc");

    const g = bld.innerGraph();
    try g.beginRegion();
    const next = try g.addElemwiseBinary(.add, carried_ref.value, inc_ref.value);
    const body_region = try g.endRegion(&[_]u32{next});
    const out_ref: api.TensorRef = .{ .value = try g.addLoop(carried_ref.value, body_region, 4) };

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try createTestFile(tmp.dir, "loop_model.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);
    try export_ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{.{ .name = "out", .tensor = out_ref }}, .{});

    var load_ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer load_ctx.deinit();

    var model = try load_ctx.loadModel(file, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const carried_t: api.Tensor = try load_ctx.vector([_]f32{1.0});
    const inc_t: api.Tensor = try load_ctx.vector([_]f32{2.0});
    try session.run(&.{ .{ .name = "carried", .value = .{ .tensor = carried_t } }, .{ .name = "inc", .value = .{ .tensor = inc_t } } });

    var vals: [1]f32 = undefined;
    {
        const out_t: api.Tensor = try session.outputTensor("out");
        try out_t.read(&vals);
    }
    // 1.0 + 2.0 * 4 trips = 9.0 (matches graph-level loop test).
    try std.testing.expectApproxEqAbs(@as(f32, 9.0), vals[0], 1e-6);
}

test "api: fromF32Quantized authors a q8_0 matmul matching the dequant reference" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    const K: usize = 64;
    const N: usize = 32;
    const M: usize = 2;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    // Float weight authored the idiomatic way: pass f32, the core quantizes.
    const wv = try allocator.alloc(f32, K * N);
    defer allocator.free(wv);
    for (wv, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) * 0.07;

    const wq = try ctx.fromF32Quantized(.q8_0, &[_]usize{ K, N }, 0, wv);
    try std.testing.expectEqual(types.DType.q8_0, wq.getDType());

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const X = try bld.name(try bld.input(.f32, &[_]usize{ M, K }), "x");
    const W = try bld.param(wq);
    const Y = try bld.matmul(X, W, 1.0);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Y}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    var xv: [M * K]f32 = undefined;
    for (&xv, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.05;
    const x_t = try ctx.fromF32(&[_]usize{ M, K }, &xv);
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = x_t } }});

    var got: [M * N]f32 = undefined;
    {
        const t = try session.runOutputTensor(&.{.{ .name = "x", .value = .{ .tensor = x_t } }}, 0);
        try t.read(&got);
    }

    // Reference: dequantize the SAME packed bytes the core produced and matmul.
    const w_packed = try quantizeWhole(allocator, &[_]usize{ K, N }, 0, wv);
    defer allocator.free(w_packed);
    const w_deq = try dequantQ8KN(allocator, w_packed, K, N);
    defer allocator.free(w_deq);
    const x_deq = try quantizeRoundTripRows(allocator, &xv, M, K);
    defer allocator.free(x_deq);
    for (0..M) |m| {
        for (0..N) |j| {
            var acc: f32 = 0;
            for (0..K) |kk| acc += x_deq[m * K + kk] * w_deq[kk * N + j];
            try std.testing.expectApproxEqAbs(acc, got[m * N + j], 1e-3);
        }
    }
}

test "api: builder op-parity wrappers compile and run (cast / gate / elemwiseBinary)" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    const N: usize = 4;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    // a (f16 input, cast to f32), b, c: y = (a_f32 - b) * c, then gate(gelu, y, c).
    const A = try bld.name(try bld.input(.f16, &[_]usize{ 1, N }), "a");
    const B = try bld.name(try bld.input(.f32, &[_]usize{ 1, N }), "b");
    const C = try bld.name(try bld.input(.f32, &[_]usize{ 1, N }), "c");
    const a_f32 = try bld.cast(A, .f32);
    const diff = try bld.elemwiseBinary(.sub, a_f32, B);
    const scaled = try bld.mul(diff, C);
    const Y = try bld.elemwiseBinary(.mul, try bld.unary(.gelu, scaled), C);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Y}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    var av: [N]f16 = undefined;
    for (&av, 0..) |*v, i| v.* = @floatFromInt(i + 2);
    var bv: [N]f32 = .{ 1.0, 1.0, 1.0, 1.0 };
    var cv: [N]f32 = .{ 0.5, 0.5, 0.5, 0.5 };
    const a_t = try ctx.fromF16(&[_]usize{ 1, N }, &av);
    const b_t = try ctx.fromF32(&[_]usize{ 1, N }, &bv);
    const c_t = try ctx.fromF32(&[_]usize{ 1, N }, &cv);
    try session.run(&.{ .{ .name = "a", .value = .{ .tensor = a_t } }, .{ .name = "b", .value = .{ .tensor = b_t } }, .{ .name = "c", .value = .{ .tensor = c_t } } });

    var got: [N]f32 = undefined;
    {
        const t = try session.runOutputTensor(&.{ .{ .name = "a", .value = .{ .tensor = a_t } }, .{ .name = "b", .value = .{ .tensor = b_t } }, .{ .name = "c", .value = .{ .tensor = c_t } } }, 0);
        try t.read(&got);
    }
    for (0..N) |i| {
        const scaled_v: f32 = (@as(f32, @floatCast(av[i])) - bv[i]) * cv[i];
        const gelu: f32 = 0.5 * scaled_v * (1.0 + std.math.tanh(0.7978845608 * (scaled_v + 0.044715 * scaled_v * scaled_v * scaled_v)));
        try std.testing.expectApproxEqAbs(gelu * cv[i], got[i], 2e-2);
    }
}

test "api: builder control-flow wrappers compile and run (If + Loop, in-process)" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    // If: select then/else by an i32 cond, all via Builder region wrappers.
    {
        var bld = api.Builder.init(&ctx);
        defer bld.deinit();
        const cond = try bld.name(try bld.input(.i32, &[_]usize{1}), "cond");
        const then_v = try bld.name(try bld.input(.f32, &[_]usize{1}), "then_v");
        const else_v = try bld.name(try bld.input(.f32, &[_]usize{1}), "else_v");
        try bld.beginRegion();
        const tr = try bld.endRegion(&[_]api.TensorRef{then_v});
        try bld.beginRegion();
        const er = try bld.endRegion(&[_]api.TensorRef{else_v});
        const out = try bld.name(try bld.ifThenElse(cond, tr, er), "out");

        var model = try ctx.compile(&bld, &[_]api.TensorRef{out}, .{});
        defer model.deinit();
        var session = try model.createSession();
        defer session.deinit();
        const given_4 = try ctx.vector([_]i32{1});
        const given_5 = try ctx.vector([_]f32{42.0});
        const given_6 = try ctx.vector([_]f32{7.0});
        try session.run(&.{ .{ .name = "cond", .value = .{ .tensor = given_4 } }, .{ .name = "then_v", .value = .{ .tensor = given_5 } }, .{ .name = "else_v", .value = .{ .tensor = given_6 } } });
        var v: [1]f32 = undefined;
        try (try session.outputTensor("out")).read(&v);
        try std.testing.expectApproxEqAbs(@as(f32, 42.0), v[0], 1e-6);
    }

    // Loop: carried += inc, 4 trips → 1 + 2*4 = 9.
    {
        var bld = api.Builder.init(&ctx);
        defer bld.deinit();
        const carried = try bld.name(try bld.input(.f32, &[_]usize{1}), "carried");
        const inc = try bld.name(try bld.input(.f32, &[_]usize{1}), "inc");
        try bld.beginRegion();
        const next = try bld.add(carried, inc);
        const body = try bld.endRegion(&[_]api.TensorRef{next});
        const out = try bld.name(try bld.loop(carried, body, 4), "out");

        var model = try ctx.compile(&bld, &[_]api.TensorRef{out}, .{});
        defer model.deinit();
        var session = try model.createSession();
        defer session.deinit();
        const carried_t = try ctx.vector([_]f32{1.0});
        const given_7 = try ctx.vector([_]f32{2.0});
        try session.run(&.{ .{ .name = "carried", .value = .{ .tensor = carried_t } }, .{ .name = "inc", .value = .{ .tensor = given_7 } } });
        var v: [1]f32 = undefined;
        try (try session.outputTensor("out")).read(&v);
        try std.testing.expectApproxEqAbs(@as(f32, 9.0), v[0], 1e-6);

        // The loop runs its carry in a copy: the caller's tensor keeps its value,
        // so the next run starts from it again, and from what the caller writes.
        try carried_t.read(&v);
        try std.testing.expectEqual(@as(f32, 1.0), v[0]);
        try session.run(&.{ .{ .name = "carried", .value = .{ .tensor = carried_t } }, .{ .name = "inc", .value = .{ .tensor = given_7 } } });
        try (try session.outputTensor("out")).read(&v);
        try std.testing.expectApproxEqAbs(@as(f32, 9.0), v[0], 1e-6);
        try carried_t.write(&[_]f32{0.0});
        try session.run(&.{ .{ .name = "carried", .value = .{ .tensor = carried_t } }, .{ .name = "inc", .value = .{ .tensor = given_7 } } });
        try (try session.outputTensor("out")).read(&v);
        try std.testing.expectApproxEqAbs(@as(f32, 8.0), v[0], 1e-6);
    }
}

test "api: a loop's carries are its own, whatever starts or ends them" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const a = try bld.name(try bld.input(.f32, &[_]usize{1}), "a");
    const b = try bld.name(try bld.input(.f32, &[_]usize{1}), "b");
    const inc = try bld.name(try bld.input(.f32, &[_]usize{1}), "inc");
    const w = try bld.paramNamed(try ctx.vector([_]f32{3.0}), "w", .{});

    // Two loops from one initial value, which is read again after both.
    try bld.beginRegion();
    const summed_body = try bld.endRegion(&[_]api.TensorRef{try bld.add(a, inc)});
    const summed = try bld.loop(a, summed_body, 4);
    try bld.beginRegion();
    const doubled_body = try bld.endRegion(&[_]api.TensorRef{try bld.add(a, a)});
    const doubled = try bld.loop(a, doubled_body, 3);
    const after = try bld.add(a, inc);

    // Carries that trade places, and a body returning an outer value.
    try bld.beginRegion();
    const swap_body = try bld.endRegion(&[_]api.TensorRef{ b, a });
    var swapped: [2]api.TensorRef = undefined;
    try bld.loopMulti(&[_]api.TensorRef{ a, b }, swap_body, 3, null, false, &swapped);
    try bld.beginRegion();
    const outer_body = try bld.endRegion(&[_]api.TensorRef{inc});
    const reset = try bld.loop(b, outer_body, 2);

    // A loop alone reading a value computed for it, which it may change in place.
    const twice = try bld.add(a, a);
    try bld.beginRegion();
    const chained_body = try bld.endRegion(&[_]api.TensorRef{try bld.add(twice, inc)});
    const chained = try bld.loop(twice, chained_body, 2);

    // A loop from a weight, which every run reads unchanged.
    try bld.beginRegion();
    const from_w_body = try bld.endRegion(&[_]api.TensorRef{try bld.add(w, inc)});
    const from_w = try bld.loop(w, from_w_body, 2);

    const outs = [_]api.TensorRef{
        try bld.name(summed, "summed"),              try bld.name(doubled, "doubled"), try bld.name(after, "after"),
        try bld.name(swapped[0], "sw_a"),            try bld.name(swapped[1], "sw_b"), try bld.name(reset, "reset"),
        try bld.name(try bld.add(inc, inc), "inc2"), try bld.name(from_w, "from_w"),   try bld.name(chained, "chained"),
    };
    var model = try ctx.compile(&bld, &outs, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();
    const ta = try ctx.vector([_]f32{1.0});
    const tb = try ctx.vector([_]f32{5.0});
    const ti = try ctx.vector([_]f32{2.0});
    const want = [_]struct { []const u8, f32 }{
        .{ "summed", 9.0 }, // 1 + 2 * 4
        .{ "doubled", 8.0 }, // 1 doubled 3 times, from the same `a`
        .{ "after", 3.0 }, // `a` itself is untouched by both loops
        .{ "sw_a", 5.0 }, .{ "sw_b", 1.0 }, // three swaps leave them traded
        .{ "reset", 2.0 }, .{ "inc2", 4.0 }, // `inc` returned as a carry, and left as it was
        .{ "from_w", 7.0 }, // 3 + 2 * 2, from a weight that stays 3
        .{ "chained", 6.0 }, // 2 * 1 + 2 * 2
    };
    for (0..2) |_| {
        try session.run(&.{ .{ .name = "a", .value = .{ .tensor = ta } }, .{ .name = "b", .value = .{ .tensor = tb } }, .{ .name = "inc", .value = .{ .tensor = ti } } });
        for (want) |wv| {
            var v: [1]f32 = undefined;
            try (try session.outputTensor(wv[0])).read(&v);
            std.testing.expectApproxEqAbs(wv[1], v[0], 1e-6) catch |e| {
                std.debug.print("output {s}\n", .{wv[0]});
                return e;
            };
        }
    }
}

test "api: symbolic input dim lets one compiled model serve multiple shapes" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    const K: usize = 4;
    const N: usize = 3;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    // `x` has a symbolic row count ("seq"). WHY THIS MATTERS: the model is compiled
    // ONCE, yet runs for any number of rows — e.g. a transformer prefill (many
    // tokens) followed by decode (one token at a time) reuse the same compiled
    // model (and its state), instead of recompiling per sequence length. The
    // declared row count (1) is just a placeholder for the free axis.
    const X = try bld.name(try bld.input(.f32, &[_]usize{ 1, K }), "x");
    try bld.symbolicDim(X, 0, "seq");
    var wv: [K * N]f32 = undefined;
    for (&wv, 0..) |*v, i| v.* = @floatFromInt(i + 1);
    const W = try bld.param(try ctx.fromF32(&[_]usize{ K, N }, &wv));
    const Y = try bld.name(try bld.matmul(X, W, 1.0), "y");

    var model = try ctx.compileOn(.cpu, &bld, &[_]api.TensorRef{Y}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const runFor = struct {
        fn go(c: *api.Context, m: *api.Session, comptime M: usize, w: []const f32) !void {
            var xv: [M * K]f32 = undefined;
            for (&xv, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast(i % 7)) - 3);
            const given_8 = try c.fromF32(&[_]usize{ M, K }, &xv);
            try m.run(&.{.{ .name = "x", .value = .{ .tensor = given_8 } }});
            var got: [M * N]f32 = undefined;
            try (try m.outputTensor("y")).read(&got);
            for (0..M) |mm| {
                for (0..N) |n| {
                    var acc: f32 = 0;
                    for (0..K) |k| acc += xv[mm * K + k] * w[k * N + n];
                    try std.testing.expectApproxEqAbs(acc, got[mm * N + n], 1e-4);
                }
            }
        }
    }.go;

    // Same compiled model, three different row counts — no recompile from scratch.
    try runFor(&ctx, &session, 2, &wv);
    try runFor(&ctx, &session, 5, &wv);
    try runFor(&ctx, &session, 1, &wv);
    const warm = model.planCacheStats();
    try std.testing.expectEqual(@as(u64, 3), warm.builds);
    try std.testing.expectEqual(@as(usize, 3), warm.entries);
    try runFor(&ctx, &session, 2, &wv);
    const reused = model.planCacheStats();
    try std.testing.expectEqual(warm.builds, reused.builds);

    // With the budget full, a new shape drops the one used longest ago (5 rows) and
    // keeps the others; dropped, it compiles again and gives the same results.
    model.plan_budget_bytes = reused.workspace_bytes;
    try runFor(&ctx, &session, 3, &wv);
    try runFor(&ctx, &session, 1, &wv);
    try runFor(&ctx, &session, 2, &wv);
    const full = model.planCacheStats();
    try std.testing.expectEqual(@as(u64, 4), full.builds);
    try std.testing.expectEqual(@as(u64, 1), full.evictions);
    try std.testing.expect(full.workspace_bytes <= full.budget_bytes);
    try runFor(&ctx, &session, 5, &wv);
    try std.testing.expectEqual(@as(u64, 5), model.planCacheStats().builds);

    // One shape over the whole budget still runs, kept alone.
    model.plan_budget_bytes = 1;
    try runFor(&ctx, &session, 4, &wv);
    try runFor(&ctx, &session, 4, &wv);
    const alone = model.planCacheStats();
    try std.testing.expectEqual(@as(usize, 1), alone.entries);
    try std.testing.expectEqual(@as(u64, 6), alone.builds);
}

test "api: symbolic compile still optimizes (parallel projections fuse) across shapes" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    const K: usize = 8;
    const Nq: usize = 4;
    const Nk: usize = 4;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    // Two projections off a SHARED input with a symbolic row count; outputs must
    // stay correct at every per-shape compile.
    const X = try bld.name(try bld.input(.f32, &[_]usize{ 1, K }), "x");
    try bld.symbolicDim(X, 0, "seq");
    var wqv: [K * Nq]f32 = undefined;
    for (&wqv, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 5)) - 2)) * 0.1;
    var wkv: [K * Nk]f32 = undefined;
    for (&wkv, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.1;
    const Wq = try bld.param(try ctx.fromF32(&[_]usize{ K, Nq }, &wqv));
    const Wk = try bld.param(try ctx.fromF32(&[_]usize{ K, Nk }, &wkv));
    const Q = try bld.matmul(X, Wq, 1.0);
    const Kp = try bld.matmul(X, Wk, 1.0);
    const Y = try bld.name(try bld.concat(&[_]api.TensorRef{ Q, Kp }, 1), "y");

    var model = try ctx.compileOn(.cpu, &bld, &[_]api.TensorRef{Y}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const check = struct {
        fn go(c: *api.Context, m: *api.Session, comptime M: usize, wq: []const f32, wk: []const f32) !void {
            var xv: [M * K]f32 = undefined;
            for (&xv, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.1;
            const given_9 = try c.fromF32(&[_]usize{ M, K }, &xv);
            try m.run(&.{.{ .name = "x", .value = .{ .tensor = given_9 } }});
            var got: [M * (Nq + Nk)]f32 = undefined;
            try (try m.outputTensor("y")).read(&got);
            for (0..M) |mm| {
                for (0..Nq) |n| {
                    var acc: f32 = 0;
                    for (0..K) |k| acc += xv[mm * K + k] * wq[k * Nq + n];
                    try std.testing.expectApproxEqAbs(acc, got[mm * (Nq + Nk) + n], 1e-4);
                }
                for (0..Nk) |n| {
                    var acc: f32 = 0;
                    for (0..K) |k| acc += xv[mm * K + k] * wk[k * Nk + n];
                    try std.testing.expectApproxEqAbs(acc, got[mm * (Nq + Nk) + Nq + n], 1e-4);
                }
            }
        }
    }.go;

    try check(&ctx, &session, 2, &wqv, &wkv);
    try check(&ctx, &session, 3, &wqv, &wkv);
}

test "api: eager inference exposes shapes during authoring (placeholder propagates)" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    // Declare a dynamic row axis with placeholder 8. Eager inference resolves the
    // whole graph at the placeholder, so shapes are queryable while authoring and
    // the placeholder propagates deterministically to derived values.
    const X = try bld.input(.f32, &[_]usize{ 8, 4 });
    try bld.symbolicDim(X, 0, "seq");
    var wv: [4 * 3]f32 = undefined;
    for (&wv, 0..) |*v, i| v.* = @floatFromInt(i);
    const W = try bld.param(try ctx.fromF32(&[_]usize{ 4, 3 }, &wv));
    const Y = try bld.matmul(X, W, 1.0);

    // Input shape = placeholder.
    try std.testing.expectEqualSlices(usize, &[_]usize{ 8, 4 }, bld.knownShape(X).?);
    // Derived shape is known immediately (no compile needed) and carries the
    // placeholder on the dynamic axis.
    try std.testing.expectEqualSlices(usize, &[_]usize{ 8, 3 }, bld.knownShape(Y).?);
    try std.testing.expectEqual(types.DType.f32, bld.dtypeOf(Y).?);
}

test "api: eager inference reports a shape error at the offending op" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const A = try bld.input(.f32, &[_]usize{ 2, 4 });
    var wv: [3 * 3]f32 = undefined; // K=3 mismatches A's K=4
    for (&wv, 0..) |*v, i| v.* = @floatFromInt(i);
    const W = try bld.param(try ctx.fromF32(&[_]usize{ 3, 3 }, &wv));
    // The error is raised right here, not deferred to compile.
    try std.testing.expectError(error.ShapeMismatch, bld.matmul(A, W, 1.0));
}

test "api: compile lowers only what the requested outputs need" {
    // Authoring something and not asking for it must not put it in the program.
    // The canary is a view of a quantized weight — an op the compiler rejects
    // outright — so if the dead branch were lowered this would fail rather than
    // silently produce a bigger program.
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const k: usize = 64;
    const n: usize = 32;
    var w_vals: [k * n]f32 = undefined;
    for (&w_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.05;
    var x_vals: [k]f32 = undefined;
    for (&x_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.1;

    const W: api.TensorRef = try bld.param(try ctx.fromF32Quantized(.q8_0, &[_]usize{ k, n }, 0, &w_vals));
    const X: api.TensorRef = try bld.param(try ctx.fromF32(&[_]usize{ 1, k }, &x_vals));
    const Y: api.TensorRef = try bld.matmul(X, W, 1.0);

    // Dead branch: never reaches an output.
    _ = try bld.unsqueeze(W, 0);

    var model = try ctx.compile(&bld, &[_]api.TensorRef{Y}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const out_t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    var out: [n]f32 = undefined;
    try out_t.read(&out);

    for (0..n) |col| {
        var acc: f32 = 0.0;
        for (0..k) |d| acc += x_vals[d] * w_vals[d * n + col];
        try std.testing.expectApproxEqAbs(acc, out[col], 0.05);
    }
}

test "api: authoring survives compilation" {
    // `compile` hands the model a copy of the graph, so the builder stays usable:
    // compile again, compile a different output, keep building. This is what lets a
    // value be evaluated mid-authoring just to look at it.
    const allocator: std.mem.Allocator = std.testing.allocator;

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    const X: api.TensorRef = try bld.param(try ctx.fromF32(&[_]usize{ 1, 2 }, &[_]f32{ 3.0, 4.0 }));
    const W: api.TensorRef = try bld.param(try ctx.fromF32(&[_]usize{ 2, 2 }, &[_]f32{ 1.0, 0.0, 0.0, 1.0 }));
    const Y: api.TensorRef = try bld.matmul(X, W, 1.0);

    {
        var m1 = try ctx.compile(&bld, &[_]api.TensorRef{Y}, .{});
        defer m1.deinit();
        var m1_session = try m1.createSession();
        defer m1_session.deinit();
        var got: [2]f32 = undefined;
        try (try m1_session.runOutputTensor(&.{}, 0)).read(&got);
        try std.testing.expectApproxEqAbs(@as(f32, 3.0), got[0], 1e-6);
    }

    // The graph is still here after compiling...
    try std.testing.expect(bld.innerGraph().nodes.items.len > 0);

    // ...so more ops build on what came before, and compile again.
    const Z: api.TensorRef = try bld.relu(try bld.add(Y, Y));
    {
        var m2 = try ctx.compile(&bld, &[_]api.TensorRef{Z}, .{});
        defer m2.deinit();
        var m2_session = try m2.createSession();
        defer m2_session.deinit();
        var got: [2]f32 = undefined;
        try (try m2_session.runOutputTensor(&.{}, 0)).read(&got);
        try std.testing.expectApproxEqAbs(@as(f32, 6.0), got[0], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 8.0), got[1], 1e-6);
    }
}

// ---------------------------------------------------------------------------
// Two models, one store: a weight one of them re-laid away
// ---------------------------------------------------------------------------

/// Two q8_0 projections off one input, summed. `Context.compile` bakes the params as
/// initializers bound to the caller's tensors, so every model compiled from this builder
/// shares those tensor ids — and the store's derived table with them.
const SharedProj = struct {
    const K: usize = 64;
    const N: usize = 32;
    const M: usize = 2;

    ctx: api.Context,
    bld: api.Builder,
    out: api.TensorRef,
    q: api.TensorRef,
    k: api.TensorRef,
    /// A second copy of q's original bytes: the swap below overwrites q's own tensor.
    q_backup: api.Tensor,
    /// Somewhere to materialize k into. A weight a layout pass re-laid has no
    /// standalone storage, so its bytes come back through `readInitializer*`
    /// rather than from a handle.
    scratch: api.Tensor,
    x: api.Tensor,

    fn init(allocator: std.mem.Allocator) !*SharedProj {
        const self = try allocator.create(SharedProj);
        errdefer allocator.destroy(self);
        self.ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });

        const qv = try allocator.alloc(f32, K * N);
        defer allocator.free(qv);
        for (qv, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.1;
        const kv = try allocator.alloc(f32, K * N);
        defer allocator.free(kv);
        for (kv, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.1;
        const q_packed = try packQ8WeightKN(allocator, qv, K, N);
        defer allocator.free(q_packed);
        const k_packed = try packQ8WeightKN(allocator, kv, K, N);
        defer allocator.free(k_packed);

        const wq = try self.ctx.fromPackedQuant(.q8_0, &[_]usize{ K, N }, 0, q_packed);
        self.q_backup = try self.ctx.fromPackedQuant(.q8_0, &[_]usize{ K, N }, 0, q_packed);
        self.scratch = try self.ctx.fromPackedQuant(.q8_0, &[_]usize{ K, N }, 0, q_packed);
        const wk = try self.ctx.fromPackedQuant(.q8_0, &[_]usize{ K, N }, 0, k_packed);

        self.bld = api.Builder.init(&self.ctx);
        const X = try self.bld.name(try self.bld.input(.f32, &[_]usize{ M, K }), "x");
        const Q = try self.bld.name(try self.bld.param(wq), "q");
        const Kp = try self.bld.name(try self.bld.param(wk), "k");
        self.out = try self.bld.add(
            try self.bld.matmul(X, Q, 1.0),
            try self.bld.matmul(X, Kp, 1.0),
        );
        self.q = Q;
        self.k = Kp;

        const xv = try allocator.alloc(f32, M * K);
        defer allocator.free(xv);
        for (xv, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.05;
        self.x = try self.ctx.fromF32(&[_]usize{ M, K }, xv);
        return self;
    }

    fn deinit(self: *SharedProj, allocator: std.mem.Allocator) void {
        self.bld.deinit();
        self.ctx.deinit();
        allocator.destroy(self);
    }
};

// Re-laying makes the derived weight the canonical store and frees the source, which is
// only sound while every program reads the derived weight. A model on the same store that
// only looks the table up names the source directly: it must keep the bytes while it is
// alive, and one compiled after they were freed must get them back out.
test "api: a table one model re-laid away is still readable by a model that only looks it up" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    const V: usize = 32;
    const K: usize = 64;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();
    const ids = try ctx.fromArray([1][3]i32{.{ 5, 0, 31 }});
    const x = try ctx.fromF32(&[_]usize{ 1, K }, &@as([K]f32, @splat(0.5)));

    const Lookup = struct {
        fn run(session: *api.Session) ![3 * K]f32 {
            try session.run(&.{});
            var out: [3 * K]f32 = undefined;
            try (try session.outputTensorAt(0)).read(&out);
            return out;
        }
    };

    for ([_]bool{ true, false }) |keep_alive| {
        // Blocked along its rows, `[V, K]`: the `[K, N]` packer's blocks, transposed.
        var blocks: [V * (K / 32) * 34]u8 = undefined;
        for (0..V * (K / 32)) |b| {
            std.mem.writeInt(u16, blocks[b * 34 ..][0..2], @bitCast(@as(f16, 0.01)), .little);
            for (blocks[b * 34 + 2 ..][0..32], 0..) |*q, i| q.* = @truncate(b *% 29 +% i *% 7);
        }
        const table = try ctx.fromPackedQuant(.q8_0, &[_]usize{ V, K }, 1, &blocks);

        var lookup = api.Builder.init(&ctx);
        defer lookup.deinit();
        const rows = try lookup.gather(try lookup.param(table), try lookup.param(ids), 0, 0);
        var project = api.Builder.init(&ctx);
        defer project.deinit();
        const logits = try project.matmul(try project.param(x), try project.permute(try project.param(table), &.{ 1, 0 }), 1.0);

        var first = try ctx.compile(&lookup, &[_]api.TensorRef{rows}, .{});
        var first_live = true;
        defer if (first_live) first.deinit();
        var first_session = try first.createSession();
        defer if (first_live) first_session.deinit();
        const reference = try Lookup.run(&first_session);
        if (!keep_alive) {
            first_session.deinit();
            first.deinit();
            first_live = false;
        }

        // Re-lays the table for its matmul, and lets go of it.
        {
            var model = try ctx.compile(&project, &[_]api.TensorRef{logits}, .{});
            defer model.deinit();
            var session = try model.createSession();
            defer session.deinit();
            try session.run(&.{});
        }

        if (keep_alive) try std.testing.expectEqualSlices(f32, &reference, &try Lookup.run(&first_session));
        var second = try ctx.compile(&lookup, &[_]api.TensorRef{rows}, .{});
        defer second.deinit();
        var second_session = try second.createSession();
        defer second_session.deinit();
        try std.testing.expectEqualSlices(f32, &reference, &try Lookup.run(&second_session));
    }
}

// A parameter is addressed by its graph value on both paths now, so the weight-swap API
// is no longer package-only: an in-process compiled model gets it too, and the swap
// reaches programs that were already compiled.
test "api: a compiled model's weights can be swapped in place" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    const P = SharedProj;
    const self = try P.init(allocator);
    defer self.deinit(allocator);

    var model = try self.ctx.compile(&self.bld, &[_]api.TensorRef{self.out}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    var reference: [P.M * P.N]f32 = undefined;
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = self.x } }});
    {
        const t = try session.outputTensorAt(0);
        try t.read(&reference);
    }

    // Point "q" at k's weight. On a target whose layout pass re-lays quantized
    // weights these have no standalone storage, so k's bytes are read out of the
    // re-laid tensor and written back into q's — which is the round trip the
    // pass's mapping has to get right, in both directions.
    try model.readInitializerByValue(self.k.value, self.scratch);
    try model.overwriteInitializerByValue(self.q.value, self.scratch);

    var swapped: [P.M * P.N]f32 = undefined;
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = self.x } }});
    {
        const t = try session.outputTensorAt(0);
        try t.read(&swapped);
    }
    // Observable: q contributed something, and it is gone.
    try std.testing.expect(!std.mem.eql(f32, &reference, &swapped));

    // Swapping back restores it, with no recompile in between.
    try model.overwriteInitializerByValue(self.q.value, self.q_backup);
    var restored: [P.M * P.N]f32 = undefined;
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = self.x } }});
    {
        const t = try session.outputTensorAt(0);
        try t.read(&restored);
    }
    try std.testing.expectEqualSlices(f32, &reference, &restored);
}

test "api: two threads on one context see only their own diagnostic" {
    // The diagnostic is per-thread precisely so a shared context cannot mix
    // failures. Both workers must RECORD before either READS, otherwise a single
    // shared slot would still look right and this would prove nothing.
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const diagnostic = @import("../diagnostic.zig");
    const Shared = struct {
        recorded: std.atomic.Value(u32) = .init(0),
        a_code: []const u8 = "",
        b_code: []const u8 = "",
    };
    var shared: Shared = .{};

    const Worker = struct {
        fn run(c: *api.Context, sh: *Shared, kernel: usize, out: *[]const u8) void {
            var bld = api.Builder.init(c);
            defer bld.deinit();
            const x = bld.input(.f32, &[_]usize{ 1, 4, 4, 2 }) catch return;
            // kernel 0 is an invalid window; kernel 9 leaves no output rows.
            _ = bld.pool2D(x, .{ .kernel_h = kernel, .kernel_w = kernel }) catch {};
            _ = sh.recorded.fetchAdd(1, .release);
            while (sh.recorded.load(.acquire) < 2) std.Thread.yield() catch {};
            out.* = diagnostic.current().code;
        }
    };

    const t_a = try std.Thread.spawn(.{}, Worker.run, .{ &ctx, &shared, 0, &shared.a_code });
    const t_b = try std.Thread.spawn(.{}, Worker.run, .{ &ctx, &shared, 9, &shared.b_code });
    t_a.join();
    t_b.join();

    try std.testing.expectEqualStrings("InvalidKernel", shared.a_code);
    try std.testing.expectEqualStrings("EmptyOutput", shared.b_code);
}

test "api: an input a run is given names the input and the mismatch" {
    // A wrong input is the most common run-time failure. Each rejection must say
    // WHICH input and WHAT disagreed, for a tensor and a host view alike.
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const x = try bld.name(try bld.input(.f32, &[_]usize{ 1, 4 }), "x");
    var model = try ctx.compile(&bld, &[_]api.TensorRef{try bld.copy(x)}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const diagnostic = @import("../diagnostic.zig");
    var vals: [4]f32 = @splat(0.0);

    // Unknown name: says what the model does take.
    const ok_shape = try ctx.fromF32(&[_]usize{ 1, 4 }, &vals);
    try std.testing.expectError(error.InvalidArgument, session.run(&.{.{ .name = "nope", .value = .{ .tensor = ok_shape } }}));
    try std.testing.expectEqualStrings("UnknownInput", diagnostic.current().code);
    try std.testing.expectEqualStrings("input", diagnostic.current().operation);
    try std.testing.expect(std.mem.find(u8, diagnostic.current().message(), "\"nope\"") != null);
    try std.testing.expect(std.mem.find(u8, diagnostic.current().message(), "\"x\"") != null);

    // Wrong rank: names the input and reports both ranks.
    const bad_rank = try ctx.fromF32(&[_]usize{ 1, 2, 2 }, &vals);
    try std.testing.expectError(error.InvalidArgument, session.run(&.{.{ .name = "x", .value = .{ .tensor = bad_rank } }}));
    try std.testing.expectEqualStrings("InputRankMismatch", diagnostic.current().code);
    const msg = diagnostic.current().message();
    try std.testing.expect(std.mem.find(u8, msg, "input \"x\"") != null);
    try std.testing.expect(std.mem.find(u8, msg, "rank=2") != null);
    try std.testing.expect(std.mem.find(u8, msg, "{ 1, 2, 2 }") != null);

    // Wrong dtype: names the input and both dtypes.
    const ints: [4]i32 = @splat(0);
    const bad_dtype = try ctx.fromPackedScalar(.i32, &[_]usize{ 1, 4 }, std.mem.sliceAsBytes(ints[0..]));
    try std.testing.expectError(error.InvalidArgument, session.run(&.{.{ .name = "x", .value = .{ .tensor = bad_dtype } }}));
    try std.testing.expectEqualStrings("InputDTypeMismatch", diagnostic.current().code);
    try std.testing.expect(std.mem.find(u8, diagnostic.current().message(), "dtype=i32") != null);

    // A host view of integers for a float input: the same, named by its element.
    const int_view = api.HostView.contiguous(.i32, &.{ 1, 4 }, std.mem.sliceAsBytes(ints[0..]));
    try std.testing.expectError(error.InvalidArgument, session.run(&.{.{ .name = "x", .value = .{ .view = int_view } }}));
    try std.testing.expectEqualStrings("InputDTypeMismatch", diagnostic.current().code);

    // The same input twice in one run.
    try std.testing.expectError(error.InvalidArgument, session.run(&.{
        .{ .name = "x", .value = .{ .tensor = ok_shape } },
        .{ .name = "x", .value = .{ .tensor = ok_shape } },
    }));
    try std.testing.expectEqualStrings("InputGivenTwice", diagnostic.current().code);

    // A failed run holds nothing of what it was given: the next one runs.
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = ok_shape } }});
}

test "api: a run reads host views in place or converted, and state is set, not given" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    // y = x + x; state_out = state_in + x, carried.
    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const X = try bld.name(try bld.input(.f32, &[_]usize{ 2, 2 }), "x");
    const StateIn = try bld.name(try bld.input(.f32, &[_]usize{ 2, 2 }), "state_in");
    const Y = try bld.name(try bld.add(X, X), "y");
    const StateOut = try bld.name(try bld.add(StateIn, X), "state_out");
    var model = try ctx.compile(&bld, &[_]api.TensorRef{ Y, StateOut }, .{
        .output_aliases = &[_]api.OutputAlias{.{ .input = StateIn, .output = StateOut }},
    });
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const diagnostic = @import("../diagnostic.zig");
    var got: [4]f32 = undefined;

    // An f32 row-major view: lent, and left as the caller had it.
    var xs = [_]f32{ 1, 2, 3, 4 };
    try session.run(&.{.{ .name = "x", .value = .{ .view = api.HostView.contiguous(.f32, &.{ 2, 2 }, std.mem.sliceAsBytes(&xs)) } }});
    try (try session.outputTensor("y")).read(&got);
    try std.testing.expectEqualSlices(f32, &.{ 2, 4, 6, 8 }, &got);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4 }, &xs);

    // f64 and transposed: converted on the way in. The state carried on from run 1.
    var xd = [_]f64{ 1, 3, 2, 4 };
    const transposed: api.HostView = .{ .data = std.mem.sliceAsBytes(&xd).ptr, .elem = .f64, .shape = &.{ 2, 2 }, .strides = &.{ 1, 2 } };
    try session.run(&.{.{ .name = "x", .value = .{ .view = transposed } }});
    try (try session.outputTensor("state_out")).read(&got);
    try std.testing.expectEqualSlices(f32, &.{ 2, 4, 6, 8 }, &got);

    // set_state: the next run starts from the value set.
    var seed = [_]f32{ 10, 20, 30, 40 };
    try session.setState("state_in", .{ .view = api.HostView.contiguous(.f32, &.{ 2, 2 }, std.mem.sliceAsBytes(&seed)) });
    seed = @splat(0); // copied in: the caller's memory is free again
    try session.run(&.{.{ .name = "x", .value = .{ .view = api.HostView.contiguous(.f32, &.{ 2, 2 }, std.mem.sliceAsBytes(&xs)) } }});
    try (try session.outputTensor("state_out")).read(&got);
    try std.testing.expectEqualSlices(f32, &.{ 11, 22, 33, 44 }, &got);
    // The state took the value: the session keeps no second copy of it.
    try std.testing.expect(!try session.store.tensorHasBacking(session.values[model.findInputIndex("state_in").?]));

    // A reset drops a value set and not yet run from.
    try session.setState("state_in", .{ .view = api.HostView.contiguous(.f32, &.{ 2, 2 }, std.mem.sliceAsBytes(&xs)) });
    try session.resetState();
    try session.run(&.{.{ .name = "x", .value = .{ .view = api.HostView.contiguous(.f32, &.{ 2, 2 }, std.mem.sliceAsBytes(&xs)) } }});
    try (try session.outputTensor("state_out")).read(&got);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4 }, &got);

    // State is set, never given to a run; a run's input is never set as state.
    try std.testing.expectError(error.InvalidArgument, session.run(&.{.{ .name = "state_in", .value = .{ .view = api.HostView.contiguous(.f32, &.{ 2, 2 }, std.mem.sliceAsBytes(&xs)) } }}));
    try std.testing.expectEqualStrings("StateInput", diagnostic.current().code);
    try std.testing.expectError(error.InvalidArgument, session.setState("x", .{ .view = api.HostView.contiguous(.f32, &.{ 2, 2 }, std.mem.sliceAsBytes(&xs)) }));
    try std.testing.expectEqualStrings("NotState", diagnostic.current().code);
}

test "api: a diagnostic names the values the author named" {
    // An integer value id means nothing to whoever wrote the graph, so the
    // message has to use their names. They live on the graph, which is the only
    // structure alive in every phase a diagnostic can fire in.
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const diagnostic = @import("../diagnostic.zig");
    diagnostic.current().clear();

    const w = try bld.name(try bld.input(.f32, &[_]usize{ 3, 3 }), "attn_weights");
    const idx = try bld.name(try bld.input(.i32, &[_]usize{ 2, 2 }), "positions");
    try std.testing.expectError(error.Unsupported, bld.gather(w, idx, 1, 2));

    const msg = diagnostic.current().message();
    try std.testing.expect(std.mem.find(u8, msg, "\"attn_weights\"") != null);
    try std.testing.expect(std.mem.find(u8, msg, "\"positions\"") != null);

    // An unnamed value still reports its id rather than nothing.
    diagnostic.current().clear();
    var bld2 = api.Builder.init(&ctx);
    defer bld2.deinit();
    const anon = try bld2.input(.f32, &[_]usize{ 3, 3 });
    try std.testing.expectError(error.RankMismatch, bld2.pool2D(anon, .{ .kernel_h = 2, .kernel_w = 2 }));
    try std.testing.expect(std.mem.find(u8, diagnostic.current().message(), "input[0] value 0") != null);
}

test "api: a diagnostic reports any op's attributes, not a hand-picked few" {
    // Attributes come from reflecting over the op union, so an op the diagnostic
    // module has never been told about still reports its own configuration. Two
    // of these (Conv2D, Softmax) printed nothing at all when the module carried a
    // hand-written case per op.
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();
    const diagnostic = @import("../diagnostic.zig");

    {
        var bld = api.Builder.init(&ctx);
        defer bld.deinit();
        diagnostic.current().clear();
        const img = try bld.input(.f32, &[_]usize{ 1, 4, 4, 2 });
        const kern = try bld.input(.f32, &[_]usize{ 3, 3, 9, 4 }); // c_in disagrees
        try std.testing.expectError(error.ShapeMismatch, bld.conv2d(img, kern, null, 2, 1, 1, 1, 1, 0, 0, 0, 1));
        const msg = diagnostic.current().message();
        try std.testing.expect(std.mem.find(u8, msg, "stride_h=2") != null);
        try std.testing.expect(std.mem.find(u8, msg, "pad_top=1") != null);
        try std.testing.expect(std.mem.find(u8, msg, "groups=1") != null);
    }
    {
        var bld = api.Builder.init(&ctx);
        defer bld.deinit();
        diagnostic.current().clear();
        const ints = try bld.input(.i32, &[_]usize{ 2, 3 });
        try std.testing.expectError(error.Unsupported, bld.softmax(ints, -1));
        try std.testing.expect(std.mem.find(u8, diagnostic.current().message(), "axis=-1") != null);
    }
}

// A quantized weight declared from values blocks along whatever its reader
// contracts over, so the author never names an axis: each case must match the
// same weight quantized along that axis by hand, bit for bit.
test "api: a quantized weight blocks along the axis its reader contracts over" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var w_vals: [8 * 64]f32 = undefined;
    for (&w_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) * 0.05;
    var x_vals: [2 * 64]f32 = undefined;
    for (&x_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.1;
    const x = try ctx.fromF32(&[_]usize{ 2, 64 }, &x_vals);
    const idx = try ctx.fromArray([1][2]i32{.{ 5, 1 }});

    const Case = enum { matmul, transposed, gather };
    for ([_]Case{ .matmul, .transposed, .gather }, [_]usize{ 0, 1, 1 }) |case, axis| {
        // matmul reads `[64, 8]`; the other two read `[8, 64]` row-wise.
        const shape: [2]usize = if (case == .matmul) .{ 64, 8 } else .{ 8, 64 };
        var out: [2][16]f32 = undefined;
        for (0..2) |by_hand| {
            var bld = api.Builder.init(&ctx);
            defer bld.deinit();
            const w = if (by_hand == 1)
                try bld.param(try ctx.fromF32Quantized(.q8_0, &shape, axis, &w_vals))
            else
                try bld.paramNamed(try ctx.fromF32(&shape, &w_vals), "w", .{ .quantize = .q8_0 });
            const y = switch (case) {
                .matmul => try bld.matmul(try bld.param(x), w, 1.0),
                .transposed => try bld.matmul(try bld.param(x), try bld.permute(w, &.{ 1, 0 }), 1.0),
                .gather => try bld.sliceLastDim(try bld.gather(w, try bld.param(idx), 0, 0), 0, 8),
            };
            var model = try ctx.compile(&bld, &[_]api.TensorRef{y}, .{});
            defer model.deinit();
            var session = try model.createSession();
            defer session.deinit();
            try session.run(&.{});
            try (try session.outputTensorAt(0)).read(&out[by_hand]);

            const ext = bld.innerGraph().values.items[@intCast(w.value)].external.?;
            try std.testing.expectEqual(@as(u8, @intCast(axis)), (try ctx.store.getConst(@intCast(ext))).quant_axis);
        }
        try std.testing.expectEqualSlices(f32, &out[1], &out[0]);
    }
}

// An axis that ends inside a block is stored with that block filled up with zeros, and
// what reads it does the same to its activation: every reader must match the same
// weight and activation padded by hand, bit for bit, also once exported and loaded.
test "api: a quantized weight's axis may end inside a block" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 2 });
    defer ctx.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const Case = enum { matmul, transposed, permuted_a, gather };
    // 1 row takes the matvec kernels and 40 the GEMM; 32 columns are re-laid in
    // groups and 10 are not.
    for (std.enums.values(Case)) |case| for ([_]usize{ 48, 33, 5 }) |k| for ([_]usize{ 1, 40 }) |m| for ([_]usize{ 32, 10 }) |n| {
        const whole = std.mem.alignForward(usize, k, 32);
        const rows_k = case == .transposed or case == .gather;
        var outs: [3][]f32 = undefined;
        var made: usize = 0;
        defer for (outs[0..made]) |o| allocator.free(o);

        for ([_]usize{ whole, k }) |width| {
            // `[width, n]` or `[n, width]`, and `[m, width]`: zeros past `k`.
            const w_vals = try allocator.alloc(f32, width * n);
            defer allocator.free(w_vals);
            for (w_vals, 0..) |*v, i| {
                const at_k, const at_n = if (rows_k) .{ i % width, i / width } else .{ i / n, i % n };
                v.* = if (at_k < k) @as(f32, @floatFromInt(@as(i32, @intCast((at_k * 7 + at_n * 13) % 23)) - 11)) * 0.05 else 0;
            }
            const x_vals = try allocator.alloc(f32, m * width);
            defer allocator.free(x_vals);
            for (x_vals, 0..) |*v, i| v.* = if (i % width < k) @as(f32, @floatFromInt(@as(i32, @intCast(((i / width) * 3 + (i % width) * 5) % 17)) - 8)) * 0.1 else 0;

            var bld = api.Builder.init(&ctx);
            defer bld.deinit();
            const w_shape: [2]usize = if (rows_k) .{ n, width } else .{ width, n };
            const w_t = try ctx.fromF32(&w_shape, w_vals);
            defer w_t.release();
            const w = try bld.paramNamed(w_t, "w", .{ .quantize = .q8_0 });
            const x_t = try ctx.fromF32(&.{ m, width }, x_vals);
            defer x_t.release();
            const y = switch (case) {
                .matmul => try bld.matmul(try bld.param(x_t), w, 1.0),
                .transposed => try bld.matmul(try bld.param(x_t), try bld.permute(w, &.{ 1, 0 }), 1.0),
                // `[m, 1, width]` heads moved to `[1, m, width]`, which a matmul would
                // otherwise read in place.
                .permuted_a => try bld.matmul(try bld.permute(try bld.unsqueeze(try bld.param(x_t), 1), &.{ 1, 0, 2 }), w, 1.0),
                .gather => try bld.sliceLastDim(try bld.gather(w, try bld.param(try ctx.fromArray([1][3]i32{.{ 5, 1, 9 }})), 0, 0), 0, k),
            };
            const file = try tmp.dir.createFile(std.testing.io, "partial.aion", .{ .read = true, .truncate = true });
            defer file.close(std.testing.io);
            try ctx.exportModel(file, &bld, &.{.{ .name = "y", .tensor = y }}, .{});
            if (width == k) {
                // The weight keeps its real shape; only its bytes are whole blocks.
                const stored = try ctx.store.getConst(@intCast(bld.innerGraph().values.items[@intCast(w.value)].external.?));
                try std.testing.expectEqualSlices(usize, &w_shape, stored.shape);
                try std.testing.expectEqual(n * whole / 32 * 34, stored.byte_len);
            }

            for ([_]bool{ false, true }) |from_file| {
                if (from_file and width == whole) continue;
                var model = if (from_file) try ctx.loadModel(file, .{}) else try ctx.compile(&bld, &[_]api.TensorRef{y}, .{});
                defer model.deinit();
                var session = try model.createSession();
                defer session.deinit();
                try session.run(&.{});
                const out = try allocator.alloc(f32, if (case == .gather) 3 * k else m * n);
                outs[made] = out;
                made += 1;
                try (try session.outputTensorAt(0)).read(out);
            }
        }
        try std.testing.expectEqualSlices(f32, outs[0], outs[1]);
        try std.testing.expectEqualSlices(f32, outs[0], outs[2]);
    };
}

// A tensor's data lives while something holds it — its creator, a builder that binds
// it, a model it is bound to — or a compiled program reads it, and goes with the last.
test "api: a tensor's data goes when its last holder lets go" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();
    var vals: [64]f32 = @splat(0.5);

    // Nothing else holds it: released, it is gone.
    const lone = try ctx.fromF32(&[_]usize{ 1, 64 }, &vals);
    lone.release();
    try std.testing.expect(!try ctx.store.tensorHasBacking(lone.id));

    // A builder holds what it binds, and a compiled program what it reads.
    var w_vals: [8 * 64]f32 = @splat(0.25);
    const w = try ctx.fromF32(&[_]usize{ 8, 64 }, &w_vals);
    const x = try ctx.fromF32(&[_]usize{ 1, 64 }, &vals);
    var bld = api.Builder.init(&ctx);
    const y = try bld.matmul(try bld.name(try bld.input(.f32, &[_]usize{ 1, 64 }), "x"), try bld.permute(try bld.param(w), &.{ 1, 0 }), 1.0);
    w.release();
    try std.testing.expect(try ctx.store.tensorHasBacking(w.id));
    var model = try ctx.compile(&bld, &[_]api.TensorRef{y}, .{});
    var session = try model.createSession();
    // The program may read `w` through a derived copy; either way the builder going
    // leaves the model its weight (checked by the run below).
    bld.deinit();

    // A run holds nothing of its inputs: released after it, they are gone.
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = x } }});
    x.release();
    try std.testing.expect(!try ctx.store.tensorHasBacking(x.id));
    var got: [8]f32 = undefined;
    try (try session.outputTensorAt(0)).read(&got);
    for (got) |g| try std.testing.expectApproxEqAbs(@as(f32, 8.0), g, 1e-4);
    session.deinit();
    model.deinit();
    model = undefined;
    // Nothing holds or reads `w` now, so neither its bytes nor a copy derived from it stay.
    try std.testing.expect(!try ctx.store.tensorHasBacking(w.id));
    try std.testing.expect(ctx.store.derivedLocate(w.id) == null);
}

// The converter's case: an f32 weight is declared, handed off and never touched again,
// so once its reader quantizes it the f32 copy must not outlive the op that did.
test "api: a quantized weight's released f32 source goes once it is quantized" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();
    var w_vals: [8 * 64]f32 = @splat(0.25);
    var x_vals: [64]f32 = @splat(0.5);

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const src = try ctx.fromF32(&[_]usize{ 8, 64 }, &w_vals);
    const w = try bld.paramNamed(src, "w", .{ .quantize = .q8_0 });
    src.release();
    try std.testing.expect(try ctx.store.tensorHasBacking(src.id));
    _ = try bld.matmul(try bld.param(try ctx.fromF32(&[_]usize{ 1, 64 }, &x_vals)), try bld.permute(w, &.{ 1, 0 }), 1.0);
    try std.testing.expect(!try ctx.store.tensorHasBacking(src.id));
}

// Quantizing streams a weight through in chunks of rows, so a chunk boundary must
// change no byte: past one chunk, along either kind of axis and from every kind of
// source, the result is the whole-tensor quantizer's exactly.
test "api: a weight quantized a chunk at a time is byte-identical to quantizing it whole" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    const Case = struct { shape: []const usize, axis: usize };
    const cases = [_]Case{
        .{ .shape = &.{ 4096, 2048 }, .axis = 0 },
        .{ .shape = &.{ 4096, 2048 }, .axis = 1 },
        .{ .shape = &.{ 3, 1024, 2048 }, .axis = 1 },
        // Axes that end inside a block.
        .{ .shape = &.{ 4100, 1030 }, .axis = 0 },
        .{ .shape = &.{ 4100, 1030 }, .axis = 1 },
        .{ .shape = &.{ 3, 2060, 1030 }, .axis = 1 },
    };
    for (cases) |case| {
        var n: usize = 1;
        for (case.shape) |d| n *= d;
        const vals = try allocator.alloc(f32, n);
        defer allocator.free(vals);
        for (vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i *% 2654435761) % 2001)) - 1000)) * 0.001;
        const want = try quantizeWhole(allocator, case.shape, case.axis, vals);
        defer allocator.free(want);
        const got = try allocator.alloc(u8, want.len);
        defer allocator.free(got);

        // The same values stored transposed (last two axes swapped), read back through
        // a strided view that undoes the swap: what a PyTorch `[out, in]` weight is.
        const rank = case.shape.len;
        const rows_n = case.shape[rank - 2];
        const cols_n = case.shape[rank - 1];
        const transposed = try allocator.alloc(f32, n);
        defer allocator.free(transposed);
        const plane = rows_n * cols_n;
        for (0..n / plane) |b| for (0..rows_n) |r| for (0..cols_n) |c| {
            transposed[b * plane + c * rows_n + r] = vals[b * plane + r * cols_n + c];
        };
        var strides: [3]isize = undefined;
        if (rank == 3) strides[0] = @intCast(plane);
        strides[rank - 2] = 1;
        strides[rank - 1] = @intCast(rows_n);

        const src_tensor = try ctx.fromF32(case.shape, vals);
        defer src_tensor.release();
        const sources = [_]api.WeightSource{
            .{ .tensor = src_tensor },
            .{ .view = .contiguous(.f32, case.shape, std.mem.sliceAsBytes(vals)) },
            .{ .view = .{ .data = @ptrCast(transposed.ptr), .elem = .f32, .shape = case.shape, .strides = strides[0..rank] } },
        };
        for (sources) |source| {
            const t = try ctx.quantize(.q8_0, case.shape, case.axis, source);
            defer t.release();
            try t.readPackedQuant(got);
            try std.testing.expectEqualSlices(u8, want, got);
        }
    }
}

// An exported package points at the weights where they already live, and the writer
// streams them into the file, so exporting never holds a second copy of the model.
test "api: an exported package reads its weights from the store as it writes them" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    const package_export = @import("package_export.zig");
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var w_vals: [8 * 64]f32 = undefined;
    for (&w_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 9)) * 0.1;
    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const x = try bld.name(try bld.input(.f32, &[_]usize{ 1, 64 }), "x");
    const w = try bld.paramNamed(try ctx.fromF32(&[_]usize{ 8, 64 }, &w_vals), "w", .{ .quantize = .q8_0 });
    const y = try bld.matmul(x, try bld.permute(w, &.{ 1, 0 }), 1.0);
    const outputs = [_]api.NamedTensorRef{.{ .name = "y", .tensor = y }};

    var pkg = try package_export.buildPackage(allocator, &ctx.store, &bld, &outputs, .{});
    defer pkg.deinit();
    for (pkg.initializers) |init| try std.testing.expect(init.data == .source);

    // What streams out is what a load reads back.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try createTestFile(tmp.dir, "streamed.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);
    try package_file.writeFile(std.testing.allocator, file, &pkg);
    var model = try ctx.loadModel(file, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();
    const xv: [64]f32 = @splat(0.5);
    const given_10 = try ctx.fromF32(&[_]usize{ 1, 64 }, &xv);
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = given_10 } }});
    var got: [8]f32 = undefined;
    try (try session.outputTensor("y")).read(&got);
    for (0..8) |r| {
        var want: f32 = 0;
        for (0..64) |kk| want += 0.5 * w_vals[r * 64 + kk];
        try std.testing.expectApproxEqAbs(want, got[r], 2e-2 * @max(1.0, @abs(want)));
    }
}

// Binding waits only for the op that fixes the axis, so the f32 source is needed
// just until then — not held for the whole model until a compile or export.
test "api: a quantized weight is bound when its first reader is added" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var w_vals: [8 * 64]f32 = @splat(0.25);
    var x_vals: [64]f32 = @splat(0.5);
    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const w = try bld.paramNamed(try ctx.fromF32(&[_]usize{ 8, 64 }, &w_vals), "w", .{ .quantize = .q8_0 });
    try std.testing.expect(bld.innerGraph().values.items[@intCast(w.value)].external == null);
    _ = try bld.matmul(try bld.param(try ctx.fromF32(&[_]usize{ 1, 64 }, &x_vals)), try bld.permute(w, &.{ 1, 0 }), 1.0);
    const ext = bld.innerGraph().values.items[@intCast(w.value)].external orelse return error.TestExpectedBound;
    try std.testing.expectEqual(@as(u8, 1), (try ctx.store.getConst(@intCast(ext))).quant_axis);
}

// A weight can be bound from a host view: the builder reads it when the op that fixes
// the axis is added, never before, and a bf16 view gets the same bytes as the f32
// values it widens to.
test "api: a weight bound from a bf16 host view quantizes like its values" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    // Values bf16 holds exactly, so widening them back is lossless.
    var w_vals: [8 * 64]f32 = undefined;
    var w_bf16: [8 * 64]u16 = undefined;
    for (&w_vals, &w_bf16, 0..) |*v, *h, i| {
        v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) * 0.125;
        h.* = @intCast(@as(u32, @bitCast(v.*)) >> 16);
    }
    var x_vals: [64]f32 = @splat(0.5);

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const view: api.HostView = .contiguous(.bf16, &[_]usize{ 8, 64 }, std.mem.sliceAsBytes(&w_bf16));
    const w = try bld.paramView(.q8_0, view, "w", null);
    // Nothing is read yet: no stored tensor exists until an op fixes the axis.
    try std.testing.expect(bld.innerGraph().values.items[@intCast(w.value)].external == null);
    _ = try bld.matmul(try bld.param(try ctx.fromF32(&[_]usize{ 1, 64 }, &x_vals)), try bld.permute(w, &.{ 1, 0 }), 1.0);

    const ext = bld.innerGraph().values.items[@intCast(w.value)].external.?;
    const got = try allocator.alloc(u8, 8 * 64 / 32 * 34);
    defer allocator.free(got);
    try ctx.store.readToPackedQuant(@intCast(ext), got);
    const want = try quantizeWhole(allocator, &[_]usize{ 8, 64 }, 1, &w_vals);
    defer allocator.free(want);
    try std.testing.expectEqualSlices(u8, want, got);
}

test "api: a quantized weight read along two axes is rejected" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var w_vals: [64 * 64]f32 = undefined;
    for (&w_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 5)) * 0.1;
    var x_vals: [64]f32 = @splat(0.5);
    const x = try ctx.fromF32(&[_]usize{ 1, 64 }, &x_vals);

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const w = try bld.paramNamed(try ctx.fromF32(&[_]usize{ 64, 64 }, &w_vals), "w", .{ .quantize = .q8_0 });
    const xr = try bld.param(x);
    _ = try bld.matmul(xr, w, 1.0);
    // The first reader fixed the axis, so the second fails where it is added.
    try std.testing.expectError(error.InvalidArgument, bld.matmul(xr, try bld.permute(w, &.{ 1, 0 }), 1.0));
}

// A compiled program holds the tensor its weight was quantized into, so a reader
// added after the compile along another axis is refused just the same.
test "api: a quantized weight read along a second axis after a compile is rejected" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var w_vals: [64 * 64]f32 = undefined;
    for (&w_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 5)) * 0.1;
    var x_vals: [64]f32 = @splat(0.5);
    const x = try ctx.fromF32(&[_]usize{ 1, 64 }, &x_vals);

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const w = try bld.paramNamed(try ctx.fromF32(&[_]usize{ 64, 64 }, &w_vals), "w", .{ .quantize = .q8_0 });
    const xr = try bld.param(x);
    var first = try ctx.compile(&bld, &[_]api.TensorRef{try bld.matmul(xr, w, 1.0)}, .{});
    defer first.deinit();
    var first_session = try first.createSession();
    defer first_session.deinit();

    try std.testing.expectError(error.InvalidArgument, bld.matmul(xr, try bld.permute(w, &.{ 1, 0 }), 1.0));
}

// With no reader to decide, a weight takes the matmul-B axis; a reader that needs
// another and arrives after that compile is refused the same way.
test "api: a quantized weight keeps the axis a compile defaulted it to" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();
    var w_vals: [64 * 64]f32 = @splat(0.25);
    var x_vals: [64]f32 = @splat(0.5);
    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const w = try bld.paramNamed(try ctx.fromF32(&[_]usize{ 64, 64 }, &w_vals), "w", .{ .quantize = .q8_0 });
    var first = try ctx.compile(&bld, &[_]api.TensorRef{w}, .{});
    defer first.deinit();
    var first_session = try first.createSession();
    defer first_session.deinit();
    const xr = try bld.param(try ctx.fromF32(&[_]usize{ 1, 64 }, &x_vals));
    try std.testing.expectError(error.InvalidArgument, bld.matmul(xr, try bld.permute(w, &.{ 1, 0 }), 1.0));
}

// The name is qualified where the weight is declared, as `paramNamed` does, so a
// reader in another scope — a tied output head — leaves it where it belongs.
test "api: a quantized weight keeps the scope it was declared in" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var w_vals: [4 * 32]f32 = @splat(0.25);
    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const scope = try bld.beginScope("embed");
    const w = try bld.paramNamed(try ctx.fromF32(&[_]usize{ 4, 32 }, &w_vals), "weight", .{ .quantize = .q8_0 });
    bld.endScope(scope);
    const head = try bld.beginScope("head");
    _ = try bld.matmul(try bld.param(try ctx.fromF32(&[_]usize{ 1, 32 }, w_vals[0..32])), try bld.permute(w, &.{ 1, 0 }), 1.0);
    bld.endScope(head);
    try std.testing.expectEqualStrings("embed/weight", bld.valueName(w).?);
}

// The builder quantizes from the caller's f32 tensor and leaves it alone: it is
// still the caller's to read, reuse or free after the compile.
test "api: a quantized weight's f32 source stays the caller's" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var w_vals: [8 * 64]f32 = @splat(0.25);
    var x_vals: [64]f32 = @splat(0.5);
    const src = try ctx.fromF32(&[_]usize{ 8, 64 }, &w_vals);

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const w = try bld.paramNamed(src, "w", .{ .quantize = .q8_0 });
    const y = try bld.matmul(try bld.param(try ctx.fromF32(&[_]usize{ 1, 64 }, &x_vals)), try bld.permute(w, &.{ 1, 0 }), 1.0);
    var model = try ctx.compile(&bld, &[_]api.TensorRef{y}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();
    try session.run(&.{});

    var got: [8]f32 = undefined;
    try (try session.outputTensorAt(0)).read(&got);
    for (got) |g| try std.testing.expectApproxEqRel(@as(f32, 8.0), g, 1e-2);
    var back: [8 * 64]f32 = undefined;
    try src.read(&back);
    try std.testing.expectEqualSlices(f32, &w_vals, &back);
}

test "api: output tensors are snapshots of their run, and a held one outlives later runs" {
    // An output handle names one run's value. Reusing one host buffer for every
    // fetch made an earlier handle silently change to a later run's value, and a
    // shape change freed the bytes a held handle still pointed at.
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const X = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "x");
    try bld.symbolicDim(X, 0, "rows");
    const W = try bld.param(try ctx.fromF32(&[_]usize{ 2, 2 }, &[_]f32{ 2, 0, 0, 2 }));
    const Y = try bld.name(try bld.matmul(X, W, 1.0), "y");

    const runRows = struct {
        fn go(c: *api.Context, m: *api.Session, comptime rows: usize, v: f32) !void {
            const xv: [rows * 2]f32 = @splat(v);
            const given_11 = try c.fromF32(&[_]usize{ rows, 2 }, &xv);
            try m.run(&.{.{ .name = "x", .value = .{ .tensor = given_11 } }});
        }
    }.go;
    const first = struct {
        fn go(t: api.Tensor) !f32 {
            var buf: [8]f32 = undefined;
            try t.read(buf[0..try t.elemCount()]);
            return buf[0];
        }
    }.go;

    {
        var model = try ctx.compileOn(.cpu, &bld, &[_]api.TensorRef{Y}, .{});
        var session = try model.createSession();

        // Held across later runs AND later fetches: keeps its own run's value.
        try runRows(&ctx, &session, 1, 1.0);
        const a = try session.outputTensor("y");
        a.hold();
        try runRows(&ctx, &session, 1, 3.0);
        const b = try session.outputTensor("y");
        try std.testing.expect(a.id != b.id);
        try std.testing.expectEqual(@as(f32, 2.0), try first(a));
        try std.testing.expectEqual(@as(f32, 6.0), try first(b));

        // Unheld fetches share one buffer: a fetch-read loop allocates nothing.
        try runRows(&ctx, &session, 1, 4.0);
        const c = try session.outputTensor("y");
        try std.testing.expectEqual(b.id, c.id);
        try std.testing.expectEqual(@as(f32, 8.0), try first(c));

        // A shape change must not free a held snapshot.
        try runRows(&ctx, &session, 3, 5.0);
        const d = try session.outputTensor("y");
        try std.testing.expectEqual(@as(usize, 3), d.shape[0]);
        try std.testing.expectEqual(@as(f32, 10.0), try first(d));
        try std.testing.expectEqual(@as(f32, 2.0), try first(a));

        // Releasing the last hold frees it.
        a.release();
        try std.testing.expect(!(try ctx.store.tensorHasBacking(a.id)));

        // A held output outlives its model.
        try runRows(&ctx, &session, 1, 7.0);
        const e = try session.outputTensor("y");
        e.hold();
        session.deinit();
        model.deinit();
        try std.testing.expectEqual(@as(f32, 14.0), try first(e));
        e.release();
        try std.testing.expect(!(try ctx.store.tensorHasBacking(e.id)));
    }
}

// Big enough to fork the pool, in the shapes each elementwise split handles: identical,
// a suffix (row) broadcast, a broadcast over a middle axis, and a lower-rank operand.
// Each row-range split must agree with a plain reference.
test "api: large elementwise, unary and cast ops agree with a reference under threads" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 4 });
    defer ctx.deinit();

    const Case = struct { a: []const usize, b: []const usize };
    const cases = [_]Case{
        .{ .a = &.{ 4, 64, 1024 }, .b = &.{ 4, 64, 1024 } }, // identical
        .{ .a = &.{ 4, 64, 1024 }, .b = &.{1024} }, // suffix row
        .{ .a = &.{ 4, 64, 1024 }, .b = &.{ 4, 1, 1024 } }, // middle-axis broadcast
        .{ .a = &.{ 1, 256, 1024 }, .b = &.{ 256, 1 } }, // lower rank, last axis broadcast
    };
    for (cases) |case| {
        var na: usize = 1;
        for (case.a) |d| na *= d;
        var nb: usize = 1;
        for (case.b) |d| nb *= d;
        const av = try allocator.alloc(f32, na);
        defer allocator.free(av);
        const bv = try allocator.alloc(f32, nb);
        defer allocator.free(bv);
        for (av, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 97)) - 48)) * 0.03;
        for (bv, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.25;

        var bld = api.Builder.init(&ctx);
        defer bld.deinit();
        const x = try bld.name(try bld.input(.f32, case.a), "x");
        const y = try bld.name(try bld.input(.f32, case.b), "y");
        const sum = try bld.add(x, y);
        const gelu = try bld.unary(.gelu, sum);
        const half = try bld.cast(sum, .f16);
        var model = try ctx.compileOn(.cpu, &bld, &[_]api.TensorRef{ sum, gelu, half }, .{});
        defer model.deinit();
        var session = try model.createSession();
        defer session.deinit();
        const given_12 = try ctx.fromF32(case.a, av);
        const given_13 = try ctx.fromF32(case.b, bv);
        try session.run(&.{ .{ .name = "x", .value = .{ .tensor = given_12 } }, .{ .name = "y", .value = .{ .tensor = given_13 } } });

        const got_sum = try allocator.alloc(f32, na);
        defer allocator.free(got_sum);
        const got_gelu = try allocator.alloc(f32, na);
        defer allocator.free(got_gelu);
        const got_half = try allocator.alloc(f16, na);
        defer allocator.free(got_half);
        try (try session.outputTensorAt(0)).read(got_sum);
        try (try session.outputTensorAt(1)).read(got_gelu);
        try (try session.outputTensorAt(2)).read(got_half);

        // Reference: numpy-style right-aligned broadcasting of `y` onto `x`'s shape.
        const rank = case.a.len;
        const off = rank - case.b.len;
        for (0..na) |i| {
            var rem = i;
            var bi: usize = 0;
            var bstride: usize = 1;
            var axis = rank;
            while (axis > 0) {
                axis -= 1;
                const coord = rem % case.a[axis];
                rem /= case.a[axis];
                if (axis < off) continue;
                const bd = case.b[axis - off];
                if (bd != 1) bi += coord * bstride;
                bstride *= bd;
            }
            const want = av[i] + bv[bi];
            try std.testing.expectEqual(want, got_sum[i]);
            try std.testing.expectEqual(@as(f16, @floatCast(want)), got_half[i]);
            const g = 0.5 * want * (1.0 + std.math.tanh(0.7978845608 * (want + 0.044715 * want * want * want)));
            try std.testing.expectApproxEqAbs(g, got_gelu[i], 1e-3);
        }
    }
}

// Row-wise ops on tensors big enough to split across threads, along the last axis
// and along a middle one: softmax, both norms, axis and full reductions, and a 2D
// transpose. The reference is computed here in f64, so a wrong row split or stride
// shows up as a whole wrong row, far outside the tolerances.
test "api: large softmax, norm, reduce and transpose ops agree with a reference under threads" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 4 });
    defer ctx.deinit();

    const B = 8;
    const T = 64;
    const D = 512;
    const n = B * T * D;
    const xv = try allocator.alloc(f32, n);
    defer allocator.free(xv);
    for (xv, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 7919) % 211)) - 105)) * 0.02;
    var gv: [D]f32 = undefined;
    var bv: [D]f32 = undefined;
    for (&gv, &bv, 0..) |*g, *b, i| {
        g.* = 0.5 + @as(f32, @floatFromInt(i % 17)) * 0.05;
        b.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.1;
    }
    const R = 384;
    const C = 640;
    const mv = try allocator.alloc(f32, R * C);
    defer allocator.free(mv);
    for (mv, 0..) |*v, i| v.* = @floatFromInt(i);

    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const x = try bld.name(try bld.input(.f32, &.{ B, T, D }), "x");
    const gamma = try bld.name(try bld.input(.f32, &.{D}), "gamma");
    const beta = try bld.name(try bld.input(.f32, &.{D}), "beta");
    const m = try bld.name(try bld.input(.f32, &.{ R, C }), "m");
    const outs = [_]api.TensorRef{
        try bld.softmax(x, -1),
        try bld.softmax(x, 1),
        try bld.rmsnorm(x, gamma, beta, 1e-6, &.{D}),
        try bld.layernorm(x, gamma, beta, 1e-5, &.{D}),
        try bld.reduceAxis(.sum, x, 2),
        try bld.reduceAxis(.mean, x, 1),
        try bld.reduce(.mean, x),
        try bld.permute(m, &.{ 1, 0 }),
    };
    var model = try ctx.compileOn(.cpu, &bld, &outs, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();
    const given_14 = try ctx.fromF32(&.{ B, T, D }, xv);
    const given_15 = try ctx.fromF32(&.{D}, &gv);
    const given_16 = try ctx.fromF32(&.{D}, &bv);
    const given_17 = try ctx.fromF32(&.{ R, C }, mv);
    try session.run(&.{ .{ .name = "x", .value = .{ .tensor = given_14 } }, .{ .name = "gamma", .value = .{ .tensor = given_15 } }, .{ .name = "beta", .value = .{ .tensor = given_16 } }, .{ .name = "m", .value = .{ .tensor = given_17 } } });

    const got = try allocator.alloc(f32, n);
    defer allocator.free(got);
    const at = struct {
        fn f(b: usize, t: usize, d: usize) usize {
            return (b * T + t) * D + d;
        }
    }.f;

    // Softmax over the last axis, then over T.
    try (try session.outputTensorAt(0)).read(got);
    for (0..B) |b| for (0..T) |t| {
        var mx: f64 = -std.math.inf(f64);
        for (0..D) |d| mx = @max(mx, xv[at(b, t, d)]);
        var sum: f64 = 0;
        for (0..D) |d| sum += @exp(@as(f64, xv[at(b, t, d)]) - mx);
        for (0..D) |d| try std.testing.expectApproxEqRel(@exp(@as(f64, xv[at(b, t, d)]) - mx) / sum, got[at(b, t, d)], 2e-3);
    };
    try (try session.outputTensorAt(1)).read(got);
    for (0..B) |b| for (0..D) |d| {
        var mx: f64 = -std.math.inf(f64);
        for (0..T) |t| mx = @max(mx, xv[at(b, t, d)]);
        var sum: f64 = 0;
        for (0..T) |t| sum += @exp(@as(f64, xv[at(b, t, d)]) - mx);
        for (0..T) |t| try std.testing.expectApproxEqRel(@exp(@as(f64, xv[at(b, t, d)]) - mx) / sum, got[at(b, t, d)], 2e-3);
    };

    // RMSNorm, then LayerNorm, over D.
    for ([_]bool{ false, true }, 2..) |centered, slot| {
        try (try session.outputTensorAt(slot)).read(got);
        for (0..B) |b| for (0..T) |t| {
            var mean: f64 = 0;
            for (0..D) |d| mean += xv[at(b, t, d)];
            mean /= D;
            const mu: f64 = if (centered) mean else 0;
            var sq: f64 = 0;
            for (0..D) |d| sq += (xv[at(b, t, d)] - mu) * (xv[at(b, t, d)] - mu);
            const eps: f64 = if (centered) 1e-5 else 1e-6;
            const inv = 1.0 / @sqrt(sq / D + eps);
            for (0..D) |d| try std.testing.expectApproxEqAbs((xv[at(b, t, d)] - mu) * inv * gv[d] + bv[d], got[at(b, t, d)], 1e-4);
        };
    }

    // Sum over D, mean over T, mean of everything.
    try (try session.outputTensorAt(4)).read(got[0 .. B * T]);
    for (0..B) |b| for (0..T) |t| {
        var sum: f64 = 0;
        for (0..D) |d| sum += xv[at(b, t, d)];
        try std.testing.expectApproxEqAbs(sum, got[b * T + t], 1e-3);
    };
    try (try session.outputTensorAt(5)).read(got[0 .. B * D]);
    var total: f64 = 0;
    for (0..B) |b| for (0..D) |d| {
        var sum: f64 = 0;
        for (0..T) |t| sum += xv[at(b, t, d)];
        total += sum;
        try std.testing.expectApproxEqAbs(sum / T, got[b * D + d], 1e-4);
    };
    try (try session.outputTensorAt(6)).read(got[0..1]);
    try std.testing.expectApproxEqAbs(total / n, got[0], 1e-4);

    // Transpose: exact.
    try (try session.outputTensorAt(7)).read(got[0 .. R * C]);
    for (0..C) |c| for (0..R) |r| try std.testing.expectEqual(mv[r * C + c], got[c * R + r]);
}

// Shapes that drive every matmul route under threads: decode rows against f32 and q8
// weights (the column-split matvecs), a q8 weight at a few rows, GEMMs big enough to
// grid and deep enough to take several K blocks, and a batched B.
test "api: matmuls agree with a reference under threads on every route" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 4 });
    defer ctx.deinit();

    const Case = struct { a: []const usize, w: []const usize, q8: bool = false };
    const cases = [_]Case{
        .{ .a = &.{ 1, 1, 2048 }, .w = &.{ 2048, 1536 } }, // decode, f32 weight
        .{ .a = &.{ 1, 1, 1024 }, .w = &.{ 1024, 2048 }, .q8 = true }, // decode, q8 weight
        .{ .a = &.{ 1, 8, 1024 }, .w = &.{ 1024, 1536 }, .q8 = true }, // a few rows, q8
        .{ .a = &.{ 256, 1024 }, .w = &.{ 1024, 768 } }, // GEMM, several K blocks
        .{ .a = &.{ 96, 512 }, .w = &.{ 512, 640 }, .q8 = true }, // GEMM, q8 weight
        .{ .a = &.{ 4, 64, 128 }, .w = &.{ 4, 128, 96 } }, // batched B
    };
    for (cases) |case| {
        const ra = case.a.len;
        const rw = case.w.len;
        const k = case.a[ra - 1];
        const n = case.w[rw - 1];
        var rows: usize = 1;
        for (case.a[0 .. ra - 1]) |d| rows *= d;
        var nw: usize = 1;
        for (case.w) |d| nw *= d;
        const av = try allocator.alloc(f32, rows * k);
        defer allocator.free(av);
        const wv = try allocator.alloc(f32, nw);
        defer allocator.free(wv);
        for (av, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 101)) - 50)) * 0.01;
        for (wv, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 89)) - 44)) * 0.0113;

        var bld = api.Builder.init(&ctx);
        defer bld.deinit();
        const x = try bld.name(try bld.input(.f32, case.a), "x");
        const w_t = try ctx.fromF32(case.w, wv);
        const w = try bld.paramNamed(w_t, "w", .{ .quantize = if (case.q8) .q8_0 else null });
        w_t.release();
        const y = try bld.matmul(x, w, 1.0);
        var model = try ctx.compileOn(.cpu, &bld, &[_]api.TensorRef{y}, .{});
        defer model.deinit();
        var session = try model.createSession();
        defer session.deinit();
        const given_18 = try ctx.fromF32(case.a, av);
        try session.run(&.{.{ .name = "x", .value = .{ .tensor = given_18 } }});
        const got = try allocator.alloc(f32, rows * n);
        defer allocator.free(got);
        try (try session.outputTensorAt(0)).read(got);

        // Batched B: C's leading dim picks B's batch; otherwise B is shared by every row.
        const batched = rw == 3;
        const m_per_batch: usize = if (batched) case.a[ra - 2] else rows;
        const tol: f32 = if (case.q8) 0.1 else 1e-3;
        for (0..rows) |r| for (0..n) |j| {
            const bb: usize = if (batched) r / m_per_batch else 0;
            var acc: f64 = 0;
            for (0..k) |kk| acc += @as(f64, av[r * k + kk]) * @as(f64, wv[(bb * k + kk) * n + j]);
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc)), got[r * n + j], tol);
        };
    }
}

/// `state_out = state_in + x @ w`, with `state_out` carried back into `state_in`:
/// a weight shared by every session, and a recurrent state each keeps its own.
fn exportAccumulator(ctx: *api.Context, file: std.Io.File) !void {
    var bld = api.Builder.init(ctx);
    defer bld.deinit();
    const w_t: api.Tensor = try ctx.fromArray([2][2]f32{ .{ 1.0, 0.0 }, .{ 0.0, 2.0 } });
    const X: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "x");
    const StateIn: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, 2 }), "state_in");
    const W: api.TensorRef = try bld.name(try bld.param(w_t), "w");
    const StateOut: api.TensorRef = try bld.add(StateIn, try bld.matmul(X, W, 1.0));
    try ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{
        .{ .name = "state_out", .tensor = StateOut },
    }, .{ .output_aliases = &[_]api.OutputAlias{.{ .input = StateIn, .output = StateOut }} });
}

fn expectState(session: *api.Session, e0: f32, e1: f32) !void {
    const out: api.Tensor = try session.outputTensor("state_out");
    var vals: [2]f32 = undefined;
    try out.read(&vals);
    try std.testing.expectApproxEqAbs(e0, vals[0], 1e-6);
    try std.testing.expectApproxEqAbs(e1, vals[1], 1e-6);
}

test "api: sessions on one model keep their own state and share its weights and plan" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try createTestFile(tmp.dir, "accumulator.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);
    try exportAccumulator(&ctx, file);

    var model = try ctx.loadModel(file, .{});
    defer model.deinit();

    var a = try model.createSession();
    defer a.deinit();
    const xa: api.Tensor = try ctx.fromArray([1][2]f32{.{ 1.0, 1.0 }});
    try a.run(&.{.{ .name = "x", .value = .{ .tensor = xa } }});
    try expectState(&a, 1.0, 2.0);

    // A second session costs its own state and nothing of the model's: no new
    // plan, no new tensor in the weights' store until it hands out an output.
    const xb: api.Tensor = try ctx.fromArray([1][2]f32{.{ 10.0, 10.0 }});
    const weights_before = ctx.store.tensors.count();
    var b = try model.createSession();
    defer b.deinit();
    try b.run(&.{.{ .name = "x", .value = .{ .tensor = xb } }});
    try std.testing.expectEqual(weights_before, ctx.store.tensors.count());
    try std.testing.expectEqual(@as(u64, 1), model.planCacheStats().builds);
    try expectState(&b, 10.0, 20.0);

    // Interleaved runs each carry their own accumulator.
    try a.run(&.{.{ .name = "x", .value = .{ .tensor = xa } }});
    try expectState(&a, 2.0, 4.0);
    try b.run(&.{.{ .name = "x", .value = .{ .tensor = xb } }});
    try expectState(&b, 20.0, 40.0);

    // The run reads what the caller's tensor holds now: inputs are read in place.
    try xa.write(&[_]f32{ 0.5, 0.0 });
    try a.run(&.{.{ .name = "x", .value = .{ .tensor = xa } }});
    try expectState(&a, 2.5, 4.0);

    // Resetting one session leaves the other's state alone.
    try a.resetState();
    try a.run(&.{.{ .name = "x", .value = .{ .tensor = xa } }});
    try expectState(&a, 0.5, 0.0);
    try b.run(&.{.{ .name = "x", .value = .{ .tensor = xb } }});
    try expectState(&b, 30.0, 60.0);
}

/// An accumulator over `width` features whose weight doubles its input: each run
/// adds `2 * x` to the carried state, so after `n` runs it holds `2 * n * x`.
fn exportWideAccumulator(ctx: *api.Context, file: std.Io.File, width: usize) !void {
    var bld = api.Builder.init(ctx);
    defer bld.deinit();
    const w_t: api.Tensor = try ctx.tensor(.f32, &[_]usize{ width, width });
    {
        const w = try std.testing.allocator.alloc(f32, width * width);
        defer std.testing.allocator.free(w);
        @memset(w, 0);
        for (0..width) |i| w[i * width + i] = 2.0;
        try w_t.write(w);
    }
    const X: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, width }), "x");
    const StateIn: api.TensorRef = try bld.name(try bld.input(.f32, &[_]usize{ 1, width }), "state_in");
    const W: api.TensorRef = try bld.name(try bld.param(w_t), "w");
    const StateOut: api.TensorRef = try bld.add(StateIn, try bld.matmul(X, W, 1.0));
    try ctx.exportModel(file, &bld, &[_]api.NamedTensorRef{
        .{ .name = "state_out", .tensor = StateOut },
    }, .{ .output_aliases = &[_]api.OutputAlias{.{ .input = StateIn, .output = StateOut }} });
}

/// Runs one session `runs` times the way the C ABI does: holding the context's
/// lock, which the run lets go of while its program executes.
const ConcurrentRunner = struct {
    session: *api.Session,
    inputs: []const api.Input = &.{},
    lock: *std.Io.Mutex,
    runs: usize,
    failure: ?anyerror = null,

    fn main(self: *ConcurrentRunner) void {
        for (0..self.runs) |_| {
            std.Io.Threaded.mutexLockUncancelable(self.lock);
            defer std.Io.Threaded.mutexUnlock(self.lock);
            self.session.runUnlocking(self.inputs, self.lock) catch |e| {
                self.failure = e;
                return;
            };
        }
    }
};

/// Sessions of one model on `threads` threads at once each end where the same
/// runs one after another would: no run sees another's activations or state.
fn expectConcurrentSessionsMatchSerial(ctx: *api.Context, file: std.Io.File, width: usize, threads: comptime_int, runs: usize) !void {
    var model = try ctx.loadModel(file, .{});
    defer model.deinit();
    var lock: std.Io.Mutex = .init;

    var sessions: [threads]api.Session = undefined;
    var made: usize = 0;
    defer for (sessions[0..made]) |*s| s.deinit();
    var inputs: [threads]api.Tensor = undefined;
    const x = try std.testing.allocator.alloc(f32, width);
    defer std.testing.allocator.free(x);
    for (&sessions, &inputs, 0..) |*s, *in, i| {
        s.* = try model.createSession();
        made += 1;
        in.* = try ctx.tensor(.f32, &[_]usize{ 1, width });
        @memset(x, @floatFromInt(i + 1));
        try in.write(x);
    }

    var given: [threads][1]api.Input = undefined;
    var runners: [threads]ConcurrentRunner = undefined;
    var handles: [threads]std.Thread = undefined;
    for (&runners, &handles, &sessions, &given, &inputs) |*r, *h, *s, *g, in| {
        g.* = .{.{ .name = "x", .value = .{ .tensor = in } }};
        r.* = .{ .session = s, .inputs = g, .lock = &lock, .runs = runs };
        h.* = try std.Thread.spawn(.{}, ConcurrentRunner.main, .{r});
    }
    for (handles) |h| h.join();

    const got = try std.testing.allocator.alloc(f32, width);
    defer std.testing.allocator.free(got);
    for (&runners, &sessions, 0..) |r, *s, i| {
        if (r.failure) |e| return e;
        const out: api.Tensor = try s.outputTensor("state_out");
        try out.read(got);
        const want: f32 = @floatFromInt(2 * runs * (i + 1));
        for (got) |v| try std.testing.expectEqual(want, v);
    }
    // Every instance was compiled because the others were busy, and one plan
    // serves them all.
    const stats = model.planCacheStats();
    try std.testing.expectEqual(@as(usize, 1), stats.entries);
    try std.testing.expectEqual(@as(u64, stats.instances), stats.builds);
    try std.testing.expect(stats.instances >= 1 and stats.instances <= threads);
}

test "api: sessions run on several threads at once, on shared and on separate lanes" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const width = 256;
    // Two runs execute at once (two lanes of two threads); the others wait.
    {
        var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 4, .lanes = 2 });
        defer ctx.deinit();
        const file = try createTestFile(tmp.dir, "wide_lanes.aion", .{ .read = true, .truncate = true });
        defer file.close(std.testing.io);
        try exportWideAccumulator(&ctx, file, width);
        try expectConcurrentSessionsMatchSerial(&ctx, file, width, 4, 200);
    }
    // One lane: runs take turns executing, their bookkeeping still overlaps.
    {
        var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 2, .lanes = 1 });
        defer ctx.deinit();
        const file = try createTestFile(tmp.dir, "wide_one_lane.aion", .{ .read = true, .truncate = true });
        defer file.close(std.testing.io);
        try exportWideAccumulator(&ctx, file, width);
        try expectConcurrentSessionsMatchSerial(&ctx, file, width, 3, 100);
    }
}

test "api: a held output outlives its session, an unheld one lasts until the next run" {
    const allocator: std.mem.Allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try createTestFile(tmp.dir, "accumulator.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);
    try exportAccumulator(&ctx, file);

    var model = try ctx.loadModel(file, .{});
    defer model.deinit();
    var session = try model.createSession();
    const given_19 = try ctx.fromArray([1][2]f32{.{ 1.0, 1.0 }});

    try session.run(&.{.{ .name = "x", .value = .{ .tensor = given_19 } }});
    const first = try session.outputTensor("state_out");
    // Fetching again within a run gives the same snapshot.
    try std.testing.expectEqual(first.id, (try session.outputTensor("state_out")).id);
    first.hold();

    // The carry is written in place by the next run; the held snapshot keeps its value.
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = given_19 } }});
    try expectState(&session, 2.0, 4.0);
    var vals: [2]f32 = undefined;
    try first.read(&vals);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1.0, 2.0 }, &vals);

    session.deinit();
    try first.read(&vals);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1.0, 2.0 }, &vals);
    first.release();
    try std.testing.expect(!(try ctx.store.tensorHasBacking(first.id)));
}

test "api: a length free at the input stays free through every view of what follows" {
    var ctx = try api.Context.initCpu(std.testing.allocator, .{ .thread_count = 1 });
    defer ctx.deinit();
    var bld = api.Builder.init(&ctx);
    defer bld.deinit();

    // Halve the steps, merge what is left with the channels, and take the last step.
    const x = try bld.name(try bld.input(.f32, &.{ 1, 8, 2 }), "x");
    try bld.symbolicDim(x, 1, "T");
    const w = try bld.param(try ctx.fromArray([1][2][2]f32{.{ .{ 1, 0 }, .{ 0, 1 } }}));
    const halved = try bld.conv1d(x, w, null, 2, 1, 0, 0, 1);
    const steps = (try bld.dims(halved)).axes[1];
    const flat = try bld.reshapeDims(halved, &.{try bld.dimOp(.mul, steps, .fixed(2))});
    const last = try bld.sliceDims(halved, &.{ .fixed(0), try bld.dimOp(.sub, steps, .fixed(1)), .fixed(0) }, &.{ .fixed(1), .fixed(1), .fixed(2) });

    var text: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer text.deinit();
    try bld.writeDim((try bld.dims(flat)).axes[0], &text.writer);
    try std.testing.expectEqualStrings("(T + 1) // 2 * 2", text.written());

    var model = try ctx.compile(&bld, &.{ flat, last }, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();
    for ([_]usize{ 1, 8, 5, 12 }) |length| {
        var data: [24]f32 = undefined;
        for (&data, 0..) |*v, i| v.* = @floatFromInt(i);
        try session.run(&.{.{ .name = "x", .value = .{ .tensor = try ctx.fromF32(&.{ 1, length, 2 }, data[0 .. length * 2]) } }});

        const kept = (length + 1) / 2;
        const out = try session.outputTensorAt(0);
        try std.testing.expectEqualSlices(usize, &.{kept * 2}, out.getShape());
        var got: [2]f32 = undefined;
        try (try session.outputTensorAt(1)).read(&got);
        const first: f32 = @floatFromInt((kept - 1) * 4);
        try std.testing.expectEqualSlices(f32, &.{ first, first + 1 }, &got);
    }

    // Too late: `halved` was worked out from the axis as it was.
    try std.testing.expectError(error.InvalidArgument, bld.symbolicDim(x, 0, "batch"));
    @import("../diagnostic.zig").current().clear();
}

test "api: a model says its shapes, free axes as formulas" {
    var ctx = try api.Context.initCpu(std.testing.allocator, .{ .thread_count = 1 });
    defer ctx.deinit();
    var bld = api.Builder.init(&ctx);
    defer bld.deinit();
    const x = try bld.name(try bld.input(.f32, &.{ 1, 8, 2 }), "x");
    try bld.symbolicDim(x, 1, "T");
    const w = try bld.param(try ctx.fromArray([1][2][2]f32{.{ .{ 1, 0 }, .{ 0, 1 } }}));
    const y = try bld.conv1d(x, w, null, 2, 1, 0, 0, 1);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try createTestFile(tmp.dir, "shapes.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);
    try ctx.exportModel(file, &bld, &.{.{ .name = "y", .tensor = y }}, .{});

    var compiled = try ctx.compile(&bld, &.{y}, .{});
    defer compiled.deinit();
    var loaded = try ctx.loadModel(file, .{});
    defer loaded.deinit();
    for ([_]*api.Model{ &compiled, &loaded }) |model| {
        for ([_][]const api.Dim{ model.inputNames()[0].dims, model.outputNames()[0].dims }, [_][3][]const u8{
            .{ "1", "T", "2" },
            .{ "1", "(T + 1) // 2", "2" },
        }) |dims, want| {
            try std.testing.expectEqual(want.len, dims.len);
            for (dims, want) |d, text| {
                var got: std.Io.Writer.Allocating = .init(std.testing.allocator);
                defer got.deinit();
                try model.writeDim(d, &got.writer);
                try std.testing.expectEqualStrings(text, got.written());
            }
        }
    }
}

test "api: a model loads from memory, used in place when aligned, and hands it back once" {
    const allocator = std.testing.allocator;
    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try createTestFile(tmp.dir, "bytes.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);
    {
        var bld = api.Builder.init(&ctx);
        defer bld.deinit();
        const x = try bld.name(try bld.input(.f32, &.{ 1, 2 }), "x");
        const w = try bld.param(try ctx.fromF32(&.{ 1, 2 }, &.{ 10, 20 }));
        try ctx.exportModel(file, &bld, &.{.{ .name = "y", .tensor = try bld.add(x, w) }}, .{});
    }
    const packed_file = try package_file.readAlloc(allocator, file);
    defer allocator.free(packed_file);
    const room = try allocator.alignedAlloc(u8, .@"64", packed_file.len + 1);
    defer allocator.free(room);

    const Owner = struct {
        fn release(p: ?*anyopaque) callconv(.c) void {
            const released: *usize = @ptrCast(@alignCast(p.?));
            released.* += 1;
        }
    };
    for ([_]usize{ 0, 1 }) |offset| {
        const bytes = room[offset..][0..packed_file.len];
        @memcpy(bytes, packed_file);
        var released: usize = 0;
        var model = try ctx.loadModelBytes(bytes, &released, Owner.release, .{});
        // Aligned bytes are the weight; others were copied, and are done with already.
        const copied = offset != 0;
        try std.testing.expectEqual(@intFromBool(copied), released);
        if (copied) @memset(bytes, 0);
        var session = try model.createSession();
        try session.run(&.{.{ .name = "x", .value = .{ .tensor = try ctx.fromF32(&.{ 1, 2 }, &.{ 1, 2 }) } }});
        var got: [2]f32 = undefined;
        try (try session.outputTensor("y")).read(&got);
        try std.testing.expectEqualSlices(f32, &.{ 11, 22 }, &got);
        session.deinit();
        model.deinit();
        try std.testing.expectEqual(@as(usize, 1), released);
    }

    // Bytes that are not a package are handed back too.
    var released: usize = 0;
    try std.testing.expectError(error.InvalidFormat, ctx.loadModelBytes(room[0..16], &released, Owner.release, .{}));
    try std.testing.expectEqual(@as(usize, 1), released);
}

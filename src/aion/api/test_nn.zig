// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! Tests for the `api.nn` layer catalog.
//!
//! Each layer is checked against a hand-computed reference rather than against
//! another Aion path, so a wrong lowering cannot agree with itself.
const std = @import("std");

const api = @import("api.zig");
const types = @import("../backend/types.zig");
const package_file = @import("../storage/aion_file/types.zig");

const nn = api.nn;
const TensorRef = api.TensorRef;

/// Context + Builder pair. Heap-allocated because the Builder borrows a pointer to
/// the Context, so neither may move after construction.
const Fixture = struct {
    ctx: api.Context,
    bld: api.Builder,

    fn init(allocator: std.mem.Allocator) !*Fixture {
        const self: *Fixture = try allocator.create(Fixture);
        self.ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
        self.bld = api.Builder.init(&self.ctx);
        return self;
    }

    fn deinit(self: *Fixture, allocator: std.mem.Allocator) void {
        self.bld.deinit();
        self.ctx.deinit();
        allocator.destroy(self);
    }
};

/// Compile `out`, run once, and read the result into `dst`.
fn runOnce(fx: *Fixture, out: TensorRef, dst: []f32) !void {
    var model = try fx.ctx.compile(&fx.bld, &[_]TensorRef{out}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();
    const t: api.Tensor = try session.runOutputTensor(&.{}, 0);
    try t.read(dst);
}

// ---------------------------------------------------------------- norms -----

test "api.nn: RMSNorm with gamma only synthesizes a zero beta" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const d: usize = 4;
    const x_vals = [_]f32{ 1.0, -2.0, 3.0, -4.0 };
    const g_vals = [_]f32{ 2.0, 0.5, 1.0, -1.0 };

    const X = try fx.bld.param(try fx.ctx.fromF32(&[_]usize{ 1, d }, &x_vals));
    const norm: nn.RMSNorm = .{ .weight = try fx.ctx.fromF32(&[_]usize{d}, &g_vals) };
    const Y = try norm.forward(&fx.bld, X);

    var got: [d]f32 = undefined;
    try runOnce(fx, Y, &got);

    // rms = sqrt(mean(x^2) + eps); y = x/rms * gamma + 0
    var msq: f32 = 0.0;
    for (x_vals) |v| msq += v * v;
    msq /= @floatFromInt(d);
    const inv: f32 = 1.0 / @sqrt(msq + 1e-6);
    for (x_vals, 0..) |v, i| {
        try std.testing.expectApproxEqAbs(v * inv * g_vals[i], got[i], 1e-5);
    }
}

test "api.nn: parameterless RMSNorm normalizes without scaling" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const d: usize = 4;
    const x_vals = [_]f32{ 3.0, 4.0, 0.0, 0.0 };

    const X = try fx.bld.param(try fx.ctx.fromF32(&[_]usize{ 1, d }, &x_vals));
    // Neither weight, so the builder's shared identity scale and shift stand in.
    const norm: nn.RMSNorm = .{ .normalized_shape = &[_]usize{d} };
    const Y = try norm.forward(&fx.bld, X);

    var got: [d]f32 = undefined;
    try runOnce(fx, Y, &got);

    const msq: f32 = (9.0 + 16.0) / 4.0;
    const inv: f32 = 1.0 / @sqrt(msq + 1e-6);
    for (x_vals, 0..) |v, i| try std.testing.expectApproxEqAbs(v * inv, got[i], 1e-5);
}

test "api.nn: RMSNorm without an explicit shape or gamma is rejected" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    // Nothing determines the normalized width, so this cannot be guessed.
    const X = try fx.bld.input(.f32, &[_]usize{ 1, 4 });
    const norm: nn.RMSNorm = .{};
    try std.testing.expectError(error.InvalidArgument, norm.forward(&fx.bld, X));
}

test "api.nn: LayerNorm applies gamma and beta" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const d: usize = 4;
    const x_vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const g_vals = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    const b_vals = [_]f32{ 0.5, 0.5, 0.5, 0.5 };

    const X = try fx.bld.param(try fx.ctx.fromF32(&[_]usize{ 1, d }, &x_vals));
    const norm: nn.LayerNorm = .{
        .weight = try fx.ctx.fromF32(&[_]usize{d}, &g_vals),
        .bias = try fx.ctx.fromF32(&[_]usize{d}, &b_vals),
    };
    const Y = try norm.forward(&fx.bld, X);

    var got: [d]f32 = undefined;
    try runOnce(fx, Y, &got);

    const mean: f32 = 2.5;
    var variance: f32 = 0.0;
    for (x_vals) |v| variance += (v - mean) * (v - mean);
    variance /= @floatFromInt(d);
    const inv: f32 = 1.0 / @sqrt(variance + 1e-5);
    for (x_vals, 0..) |v, i| {
        try std.testing.expectApproxEqAbs((v - mean) * inv + 0.5, got[i], 1e-4);
    }
}

test "api.nn: the Builder shares one identity constant across same-width norms" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const d: usize = 8;
    const g = try fx.ctx.fromF32(&[_]usize{d}, &@as([d]f32, @splat(1.0)));
    const X = try fx.bld.input(.f32, &[_]usize{ 1, d });

    const n1: nn.RMSNorm = .{ .weight = g, .name = "n1" };
    const n2: nn.RMSNorm = .{ .weight = g, .name = "n2" };
    _ = try n1.forward(&fx.bld, X);
    const before = fx.bld.graph.values.items.len;
    _ = try n2.forward(&fx.bld, X);
    // The second norm adds its op and nothing else: gamma is the one weight `g` was
    // bound as, and the zero beta is the shared width-8 constant.
    try std.testing.expectEqual(before + 1, fx.bld.graph.values.items.len);

    const zeros8 = try fx.bld.zeros(d);
    const zeros4 = try fx.bld.zeros(4);
    try std.testing.expect(zeros8.value != zeros4.value);
    try std.testing.expectEqualStrings("const.zeros.8", fx.bld.valueName(zeros8).?);
    try std.testing.expectEqualStrings("const.zeros.4", fx.bld.valueName(zeros4).?);
}

// ------------------------------------------------------- linear / embed -----

test "api.nn: Linear alpha folds the output scale into the matmul" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const x_vals = [_]f32{ 1.0, 2.0 };
    const w_vals = [_]f32{ 1.0, 0.0, 0.0, 1.0 }; // identity [2,2]

    const X = try fx.bld.param(try fx.ctx.fromF32(&[_]usize{ 1, 2 }, &x_vals));
    const lin: nn.Linear = .{ .weight = try fx.ctx.fromF32(&[_]usize{ 2, 2 }, &w_vals), .alpha = 3.0 };
    const Y = try lin.forward(&fx.bld, X);

    var got: [2]f32 = undefined;
    try runOnce(fx, Y, &got);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), got[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), got[1], 1e-6);
}

test "api.nn: Embedding lookup and a tied output head share one table" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const vocab: usize = 3;
    const dim: usize = 2;
    const table = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 }; // rows: [1,2] [3,4] [5,6]

    const tab = try fx.ctx.fromF32(&[_]usize{ vocab, dim }, &table);
    const emb: nn.Embedding = .{ .weight = tab, .name = "embed" };
    const ids = try fx.bld.param(try fx.ctx.from(&[_]usize{ 1, 2 }, &[_]i32{ 2, 0 }));
    const Looked = try emb.forward(&fx.bld, ids);

    // A tied head holds the same tensor, so it reads the one weight the table was
    // bound as: no second copy, and no `lm_head/weight`.
    const head: nn.Linear = .{ .weight = tab, .name = "lm_head" };
    const weights_before = fx.bld.weights.count();
    _ = try head.forward(&fx.bld, try fx.bld.input(.f32, &[_]usize{ 1, dim }));
    try std.testing.expectEqual(weights_before, fx.bld.weights.count());
    try std.testing.expect(!fx.bld.hasParamNamed("lm_head/weight"));

    var got: [4]f32 = undefined;
    try runOnce(fx, Looked, &got);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), got[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), got[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), got[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), got[3], 1e-6);
}

// --------------------------------------------------------------- blocks -----

test "api.nn: GatedMLP gelu path computes gelu(gate) * up" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    // in=2, ffn=2. gate = identity, up = identity, down = identity.
    const eye = try fx.ctx.fromF32(&[_]usize{ 2, 2 }, &[_]f32{ 1.0, 0.0, 0.0, 1.0 });
    const x_vals = [_]f32{ 1.0, -1.0 };

    const X = try fx.bld.param(try fx.ctx.fromF32(&[_]usize{ 1, 2 }, &x_vals));
    const mlp: nn.GatedMLP = .{
        .gate_proj = .{ .weight = eye },
        .up_proj = .{ .weight = eye },
        .down_proj = .{ .weight = eye },
        .act = .gelu,
    };
    const Y = try mlp.forward(&fx.bld, X);

    var got: [2]f32 = undefined;
    try runOnce(fx, Y, &got);

    // gelu(x) * x, elementwise, with identity projections.
    for (x_vals, 0..) |v, i| {
        const cdf: f32 = 0.5 * (1.0 + std.math.tanh(@as(f32, 0.7978845608) * (v + 0.044715 * v * v * v)));
        try std.testing.expectApproxEqAbs(v * cdf * v, got[i], 2e-3);
    }
}

test "api.nn: GatedMLP silu path multiplies the two projections" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    // in=1, ffn=2.
    const gate = [_]f32{ 1.0, 2.0 }; // [2, 1]
    const up = [_]f32{ 10.0, 20.0 }; // [2, 1]
    const down = [_]f32{ 1.0, 1.0 }; // [1, 2] sums the two ffn lanes
    const x_vals = [_]f32{1.0};

    const X = try fx.bld.param(try fx.ctx.fromF32(&[_]usize{ 1, 1 }, &x_vals));
    const mlp: nn.GatedMLP = .{
        .gate_proj = .{ .weight = try fx.ctx.fromF32(&[_]usize{ 2, 1 }, &gate) },
        .up_proj = .{ .weight = try fx.ctx.fromF32(&[_]usize{ 2, 1 }, &up) },
        .down_proj = .{ .weight = try fx.ctx.fromF32(&[_]usize{ 1, 2 }, &down) },
    };
    const Y = try mlp.forward(&fx.bld, X);

    var got: [1]f32 = undefined;
    try runOnce(fx, Y, &got);

    // silu(gate) * up, summed: silu(1)*10 + silu(2)*20
    const s1: f32 = 1.0 / (1.0 + @exp(@as(f32, -1.0)));
    const s2: f32 = 2.0 / (1.0 + @exp(@as(f32, -2.0)));
    try std.testing.expectApproxEqAbs(s1 * 10.0 + s2 * 20.0, got[0], 1e-3);
}

test "api.nn: a q8_0 GatedMLP runs against a rank-3 activation" {
    // The shape a real transformer has: a `[batch, seq, dim]` residual stream and
    // quantized `[out, in]` projections, blocked along `in`.
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const in: usize = 64;
    const ffn: usize = 32;

    var gate_vals: [in * ffn]f32 = undefined;
    var up_vals: [in * ffn]f32 = undefined;
    for (&gate_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.05;
    for (&up_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.05;
    var down_vals: [ffn * in]f32 = undefined;
    for (&down_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.05;

    const X = try fx.bld.name(try fx.bld.input(.f32, &[_]usize{ 1, 4, in }), "x");
    // f32 weights the layers quantize as they bind, as a converter does.
    const mlp: nn.GatedMLP = .{
        .gate_proj = .{ .weight = try fx.ctx.fromF32(&[_]usize{ ffn, in }, &gate_vals), .dtype = .q8_0 },
        .up_proj = .{ .weight = try fx.ctx.fromF32(&[_]usize{ ffn, in }, &up_vals), .dtype = .q8_0 },
        .down_proj = .{ .weight = try fx.ctx.fromF32(&[_]usize{ in, ffn }, &down_vals), .dtype = .q8_0 },
    };
    const Y = try mlp.forward(&fx.bld, X);

    var model = try fx.ctx.compile(&fx.bld, &[_]TensorRef{Y}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    var x_vals: [4 * in]f32 = undefined;
    for (&x_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.1;
    const given_1 = try fx.ctx.fromF32(&[_]usize{ 1, 4, in }, &x_vals);
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = given_1 } }});

    var got: [4 * in]f32 = undefined;
    try (try session.outputTensorAt(0)).read(&got);
    for (got) |v| try std.testing.expect(std.math.isFinite(v));
}

test "api.nn: fusing a split GatedMLP reclaims the weights it replaced" {
    // The reason `GatedMLP` describes gate and up as two projections rather than one
    // pre-concatenated weight: the compiler fuses them, and the model layer then
    // frees the originals — so split storage costs exactly what pre-fused storage
    // would. Without the reclamation, fusion would *add* a full copy of every fused
    // weight, which on a multi-GB model is hundreds of MB.
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(std.testing.io, "fused_mlp.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    const in: usize = 64;
    const ffn: usize = 32;

    var gate_vals: [in * ffn]f32 = undefined;
    var up_vals: [in * ffn]f32 = undefined;
    for (&gate_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.05;
    for (&up_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.05;
    var down_vals: [ffn * in]f32 = undefined;
    for (&down_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.05;

    var x_vals: [4 * in]f32 = undefined;
    for (&x_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.1;

    {
        const fx = try Fixture.init(allocator);
        defer fx.deinit(allocator);

        const X = try fx.bld.name(try fx.bld.input(.f32, &[_]usize{ 1, 4, in }), "x");
        const mlp: nn.GatedMLP = .{
            .gate_proj = .{ .weight = try fx.ctx.fromF32Quantized(.q8_0, &[_]usize{ ffn, in }, 1, &gate_vals) },
            .up_proj = .{ .weight = try fx.ctx.fromF32Quantized(.q8_0, &[_]usize{ ffn, in }, 1, &up_vals) },
            .down_proj = .{ .weight = try fx.ctx.fromF32Quantized(.q8_0, &[_]usize{ in, ffn }, 1, &down_vals) },
            .name = "mlp",
        };
        const Y = try fx.bld.name(try mlp.forward(&fx.bld, X), "y");
        try fx.ctx.exportModel(file, &fx.bld, &[_]api.NamedTensorRef{.{ .name = "y", .tensor = Y }}, .{});
    }

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var model = try ctx.loadModel(file, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const given_2 = try ctx.fromF32(&[_]usize{ 1, 4, in }, &x_vals);
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = given_2 } }});

    var before: [4 * in]f32 = undefined;
    try (try session.outputTensor("y")).read(&before);

    // The fused-away weight is still addressable by name: reading it gathers the
    // columns back out of the fused tensor, since its own buffer is gone.
    const probe: api.Tensor = try ctx.tensor(.q8_0, &[_]usize{ ffn, in });
    try model.readInitializerByDebugName("mlp/gate_proj/weight", probe);

    // And swapping it writes through to the fused tensor's sub-region. Zeroing the
    // gate must change the output, or the write went somewhere unread.
    const zeros: api.Tensor = try ctx.fromF32Quantized(.q8_0, &[_]usize{ ffn, in }, 1, &@as([in * ffn]f32, @splat(0.0)));
    try model.overwriteInitializerByDebugName("mlp/gate_proj/weight", zeros);
    try session.run(&.{.{ .name = "x", .value = .{ .tensor = given_2 } }});

    var after: [4 * in]f32 = undefined;
    try (try session.outputTensor("y")).read(&after);

    // silu(0) * up == 0, so the whole block collapses to zero.
    for (after) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.0), v, 1e-6);
    var changed: bool = false;
    for (before) |v| {
        if (@abs(v) > 1e-6) changed = true;
    }
    try std.testing.expect(changed);
}

test "api.nn: a symbolic-shape model loads with a 2-D quantized weight" {
    // The shape a real decoder has: a free `seq` axis, so the loader instantiates a
    // concrete graph per shape from the package's shape terms rather than reusing an
    // authored one. A quantized weight is stored at its natural `[N, K]` rank and has
    // to survive that round trip.
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(std.testing.io, "sym_q8.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    const k: usize = 64;
    const n: usize = 32;
    const vocab: usize = 128;

    var w_vals: [k * n]f32 = undefined;
    for (&w_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.05;

    {
        const fx = try Fixture.init(allocator);
        defer fx.deinit(allocator);

        // Authoring placeholder of 1 on the free axis; the loader supplies the real one.
        const Tokens = try fx.bld.name(try fx.bld.input(.i32, &[_]usize{ 1, 1 }), "tokens");
        try fx.bld.symbolicDim(Tokens, 1, "seq");

        // The activation is produced by a lookup, so its shape reaches the package as
        // symbolic terms rather than as a public input's bound shape.
        var tab_vals: [vocab * k]f32 = undefined;
        for (&tab_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.1;
        const emb: nn.Embedding = .{
            .weight = try fx.ctx.fromF32Quantized(.q8_0, &[_]usize{ vocab, k }, 1, &tab_vals),
            .name = "embed",
        };
        const X = try emb.forward(&fx.bld, Tokens);

        // The quantized weight feeds the matmul in the layout it was stored in.
        const fc: nn.Linear = .{
            .weight = try fx.ctx.fromF32Quantized(.q8_0, &[_]usize{ n, k }, 1, &w_vals),
            .name = "fc",
        };
        const Y = try fx.bld.name(try fc.forward(&fx.bld, X), "y");

        try fx.ctx.exportModel(file, &fx.bld, &[_]api.NamedTensorRef{.{ .name = "y", .tensor = Y }}, .{
            .input_roles = &[_]api.InputRoleDecl{.{ .input = Tokens, .kind = .tokens, .axis = 1 }},
        });
    }

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();

    var model = try ctx.loadModel(file, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    const seq: usize = 3;
    const given_3 = try ctx.from(&[_]usize{ 1, seq }, &[_]i32{ 1, 5, 9 });
    try session.run(&.{.{ .name = "tokens", .value = .{ .tensor = given_3 } }});

    var got: [seq * n]f32 = undefined;
    try (try session.outputTensor("y")).read(&got);
    for (got) |v| try std.testing.expect(std.math.isFinite(v));
}

test "api.nn: a free axis survives a layer's reshape" {
    // A layer that reshapes must not freeze an axis the caller declared free. This is
    // the case that broke the Gemma port: `project` split the head dim using the
    // *concrete* dims it read back, so `seq` was pinned to its authoring placeholder
    // of 1 and the model could only ever run one token at a time.
    //
    // The declaration happens once, on the input. Nothing tells the layer about it.
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(std.testing.io, "free_axis.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    const heads: usize = 2;
    const head_dim: usize = 4;
    const model_dim: usize = heads * head_dim;
    const vocab: usize = 16;

    var tab_vals: [vocab * model_dim]f32 = undefined;
    for (&tab_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.1;
    var proj_vals: [model_dim * model_dim]f32 = undefined;
    for (&proj_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 5)) - 2)) * 0.2;

    {
        const fx = try Fixture.init(allocator);
        defer fx.deinit(allocator);

        const Tokens = try fx.bld.name(try fx.bld.input(.i32, &[_]usize{ 1, 1 }), "tokens");
        try fx.bld.symbolicDim(Tokens, 1, "seq");

        const emb: nn.Embedding = .{
            .weight = try fx.ctx.fromF32(&[_]usize{ vocab, model_dim }, &tab_vals),
            .name = "embed",
        };
        const X = try emb.forward(&fx.bld, Tokens);

        // The symbol reached a value two ops downstream of the input purely by
        // propagation — a gather and then whatever the layer does.
        try std.testing.expectEqual(fx.bld.dimNamed("seq").?, (try fx.bld.dims(X)).axes[1]);

        // A reader layer: no K/V projections, so `project` returns Q alone.
        const proj = try fx.ctx.fromF32(&[_]usize{ model_dim, model_dim }, &proj_vals);
        const attn: nn.Attention = .{
            .q_proj = .{ .weight = proj },
            .o_proj = .{ .weight = proj },
            .heads = heads,
            .kv_heads = 1,
            .head_dim = head_dim,
            .scale = 1.0,
            .name = "self_attn",
        };

        const projected = try attn.project(&fx.bld, X);
        try std.testing.expect(projected.k == null);
        try std.testing.expect(projected.v == null);

        // The point of the whole exercise: axis 1 of the reshaped Q is still free.
        try std.testing.expectEqual(fx.bld.dimNamed("seq").?, (try fx.bld.dims(projected.q)).axes[1]);

        const Y = try fx.bld.name(projected.q, "q");
        try fx.ctx.exportModel(file, &fx.bld, &[_]api.NamedTensorRef{.{ .name = "q", .tensor = Y }}, .{
            .input_roles = &[_]api.InputRoleDecl{.{ .input = Tokens, .kind = .tokens, .axis = 1 }},
        });
    }

    var ctx = try api.Context.initCpu(allocator, .{ .thread_count = 1 });
    defer ctx.deinit();
    var model = try ctx.loadModel(file, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    // One compile, two sequence lengths. Before the symbol was propagated the second
    // of these failed with `ShapeMismatch` inside the reshape.
    for ([_]usize{ 1, 5 }) |seq| {
        var ids: [5]i32 = undefined;
        for (0..seq) |i| ids[i] = @intCast(i + 1);
        const given_4 = try ctx.from(&[_]usize{ 1, seq }, ids[0..seq]);
        try session.run(&.{.{ .name = "tokens", .value = .{ .tensor = given_4 } }});

        const out = try session.outputTensor("q");
        var got: [5 * heads * head_dim]f32 = undefined;
        const want: usize = seq * heads * head_dim;
        try std.testing.expectEqual(want, out.elemCount());
        try (out).read(got[0..want]);
        for (got[0..want]) |v| try std.testing.expect(std.math.isFinite(v));
    }
}

// The same case, compiled in process instead of round-tripped through a file.
//
// `ctx.compile` used to carry only symbolic INPUT axes: a reshape's target sizes went in
// as the authoring placeholders, so this model could only ever run at seq 1 — exactly the
// bug the loaded path above exists to catch, still live on the other path. Both paths
// snapshot the same template now, so the reshape's free axis is symbolic either way.
test "api.nn: a free axis survives a reshape in a compiled model" {
    const allocator = std.testing.allocator;
    const heads: usize = 2;
    const head_dim: usize = 4;
    const model_dim: usize = heads * head_dim;
    const vocab: usize = 16;

    var tab_vals: [vocab * model_dim]f32 = undefined;
    for (&tab_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.1;
    var proj_vals: [model_dim * model_dim]f32 = undefined;
    for (&proj_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 5)) - 2)) * 0.2;

    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const Tokens = try fx.bld.name(try fx.bld.input(.i32, &[_]usize{ 1, 1 }), "tokens");
    try fx.bld.symbolicDim(Tokens, 1, "seq");

    const emb: nn.Embedding = .{
        .weight = try fx.ctx.fromF32(&[_]usize{ vocab, model_dim }, &tab_vals),
        .name = "embed",
    };
    const X = try emb.forward(&fx.bld, Tokens);

    const proj = try fx.ctx.fromF32(&[_]usize{ model_dim, model_dim }, &proj_vals);
    const attn: nn.Attention = .{
        .q_proj = .{ .weight = proj },
        .o_proj = .{ .weight = proj },
        .heads = heads,
        .kv_heads = 1,
        .head_dim = head_dim,
        .scale = 1.0,
        .name = "self_attn",
    };

    const projected = try attn.project(&fx.bld, X);
    const Y = try fx.bld.name(projected.q, "q");

    var model = try fx.ctx.compile(&fx.bld, &[_]TensorRef{Y}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    // One compile, two sequence lengths.
    for ([_]usize{ 1, 5 }) |seq| {
        var ids: [5]i32 = undefined;
        for (0..seq) |i| ids[i] = @intCast(i + 1);
        const given_5 = try fx.ctx.from(&[_]usize{ 1, seq }, ids[0..seq]);
        try session.run(&.{.{ .name = "tokens", .value = .{ .tensor = given_5 } }});

        const out = try session.outputTensor("q");
        var got: [5 * heads * head_dim]f32 = undefined;
        const want: usize = seq * heads * head_dim;
        try std.testing.expectEqual(want, out.elemCount());
        try out.read(got[0..want]);
        for (got[0..want]) |v| try std.testing.expect(std.math.isFinite(v));
    }
}

// A parameter is addressable by the name its author gave it on both paths: a package
// persists debug names and a Builder has them in hand. This was package-only before —
// `debugNames` returned an empty slice for a compiled model.
test "api.nn: a compiled model's weights are addressable by debug name" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const w = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const X = try fx.bld.name(try fx.bld.input(.f32, &[_]usize{ 1, 2 }), "x");
    const lin: nn.Linear = .{ .weight = try fx.ctx.fromF32(&[_]usize{ 2, 2 }, &w), .name = "proj" };
    const Y = try lin.forward(&fx.bld, X);

    var model = try fx.ctx.compile(&fx.bld, &[_]TensorRef{Y}, .{});
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();
    try std.testing.expect(model.debugNames().len != 0);

    // The name the layer gave it: scopes join with "/".
    try std.testing.expect(fx.bld.hasParamNamed("proj/weight"));
    const weight = try model.initializerTensorByDebugName("proj/weight");
    var got: [4]f32 = undefined;
    try weight.read(&got);
    try std.testing.expectEqualSlices(f32, &w, &got);
}

test "api.nn: GLU gates one half of a projection with the other" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    // in=1, out=4 -> halves of width 2. `[4, 1]`, one weight per output.
    const w = [_]f32{ 1.0, 2.0, 0.0, 100.0 };
    const X = try fx.bld.param(try fx.ctx.fromF32(&[_]usize{ 1, 1 }, &[_]f32{1.0}));
    const glu: nn.GLU = .{ .proj = .{ .weight = try fx.ctx.fromF32(&[_]usize{ 4, 1 }, &w) } };
    const Y = try glu.forward(&fx.bld, X);

    var got: [2]f32 = undefined;
    try runOnce(fx, Y, &got);

    // a = [1, 2], b = [0, 100] -> a * sigmoid(b)
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), got[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), got[1], 1e-5);
}

test "api.nn: GatedMLP rejects gate and up projections of different widths" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    // The halves are multiplied elementwise, so unequal ffn widths cannot work.
    const mlp: nn.GatedMLP = .{
        .gate_proj = .{ .weight = try fx.ctx.fromF32(&[_]usize{ 3, 1 }, &[_]f32{ 1.0, 2.0, 3.0 }) },
        .up_proj = .{ .weight = try fx.ctx.fromF32(&[_]usize{ 2, 1 }, &[_]f32{ 1.0, 2.0 }) },
        .down_proj = .{ .weight = try fx.ctx.fromF32(&[_]usize{ 1, 1 }, &[_]f32{1.0}) },
    };
    const X = try fx.bld.input(.f32, &[_]usize{ 1, 1 });
    try std.testing.expectError(error.InvalidArgument, mlp.forward(&fx.bld, X));
}

// ----------------------------------------------------------- containers -----

test "api.nn: Sequential chains layers and Residual scales the branch" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const eye = try fx.ctx.fromF32(&[_]usize{ 2, 2 }, &[_]f32{ 1.0, 0.0, 0.0, 1.0 });
    const eye2 = try fx.ctx.fromF32(&[_]usize{ 2, 2 }, &[_]f32{ 1.0, 0.0, 0.0, 1.0 });
    const x_vals = [_]f32{ 1.0, -2.0 };

    const layers = .{
        nn.Linear{ .weight = eye },
        nn.Activation{ .kind = .relu },
        nn.Linear{ .weight = eye2 },
    };
    const Stack = nn.Sequential(@TypeOf(layers));

    // x + 0.5 * relu(x), with identity projections.
    const block: nn.Residual(Stack) = .{ .body = .{ .layers = layers }, .scale = 0.5, .name = "block" };
    const X = try fx.bld.param(try fx.ctx.fromF32(&[_]usize{ 1, 2 }, &x_vals));
    const Y = try block.forward(&fx.bld, X);

    // Children are named by position, under the residual's `body`.
    try std.testing.expect(fx.bld.hasParamNamed("block/body/0/weight"));
    try std.testing.expect(fx.bld.hasParamNamed("block/body/2/weight"));

    var got: [2]f32 = undefined;
    try runOnce(fx, Y, &got);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), got[0], 1e-6); // 1 + 0.5*1
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), got[1], 1e-6); // -2 + 0.5*0
}

// ---------------------------------------------------- constant helpers ------

test "api.nn: scale and softcap use one-element constants" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const x_vals = [_]f32{ 0.0, 30.0, -30.0, 1.0 };
    const X = try fx.bld.param(try fx.ctx.fromF32(&[_]usize{ 1, 4 }, &x_vals));

    const Scaled = try nn.scale(&fx.bld, X, 2.0);
    const Capped = try nn.softcap(&fx.bld, Scaled, 10.0);

    // A no-op factor must not add a node at all.
    try std.testing.expectEqual(X.value, (try nn.scale(&fx.bld, X, 1.0)).value);
    try std.testing.expectEqual(X.value, (try nn.shift(&fx.bld, X, 0.0)).value);
    // A disabled cap is likewise a pass-through.
    try std.testing.expectEqual(X.value, (try nn.softcap(&fx.bld, X, 0.0)).value);

    var got: [4]f32 = undefined;
    try runOnce(fx, Capped, &got);
    for (x_vals, 0..) |v, i| {
        const want: f32 = 10.0 * std.math.tanh(v * 2.0 / 10.0);
        try std.testing.expectApproxEqAbs(want, got[i], 1e-4);
    }
}

test "api.nn: identical scalars are bound once" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const a = try fx.bld.constant(0.5);
    const b = try fx.bld.constant(0.5);
    const c = try fx.bld.constant(0.25);

    try std.testing.expectEqual(a.value, b.value);
    try std.testing.expect(a.value != c.value);
    // -0.0 and 0.0 are distinct bit patterns and must not collide.
    try std.testing.expect((try fx.bld.constant(0.0)).value != (try fx.bld.constant(-0.0)).value);
}

// ------------------------------------------------------------ depthwise -----

test "api.nn: Conv1D.depthwise derives groups and rejects a dense weight" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const channels: usize = 3;
    // [k=1, c_in/groups=1, c_out=3] scales each channel independently.
    const w = [_]f32{ 2.0, 3.0, 4.0 };
    const dense: nn.Conv1D = .{ .weight = try fx.ctx.fromF32(&[_]usize{ 1, 1, channels }, &w) };
    const dw = try dense.depthwise();
    // Derived from the weight, so "groups == channels" cannot be set wrong.
    try std.testing.expectEqual(channels, dw.groups);

    const x_vals = [_]f32{ 1.0, 1.0, 1.0 };
    const X = try fx.bld.param(try fx.ctx.fromF32(&[_]usize{ 1, 1, channels }, &x_vals));
    const Y = try dw.forward(&fx.bld, X);

    var got: [3]f32 = undefined;
    try runOnce(fx, Y, &got);
    for (w, 0..) |wv, i| try std.testing.expectApproxEqAbs(wv, got[i], 1e-6);

    // c_in/groups != 1 is not depthwise.
    const wide: nn.Conv1D = .{ .weight = try fx.ctx.fromF32(&[_]usize{ 1, 2, 2 }, &[_]f32{ 1, 2, 3, 4 }) };
    try std.testing.expectError(error.InvalidArgument, wide.depthwise());
}

// --------------------------------------------------------------- naming -----

test "api.nn: weights are named by the path of the layer that holds them" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const eye = try fx.ctx.fromF32(&[_]usize{ 2, 2 }, &[_]f32{ 1.0, 0.0, 0.0, 1.0 });
    const up = try fx.ctx.fromF32(&[_]usize{ 2, 2 }, &[_]f32{ 1.0, 0.0, 0.0, 1.0 });
    const down = try fx.ctx.fromF32(&[_]usize{ 2, 2 }, &[_]f32{ 1.0, 0.0, 0.0, 1.0 });
    const X = try fx.bld.input(.f32, &[_]usize{ 1, 2 });

    // A composite names its children by field; nothing is numbered.
    const mlp: nn.GatedMLP = .{
        .gate_proj = .{ .weight = eye },
        .up_proj = .{ .weight = up },
        .down_proj = .{ .weight = down },
        .name = "mlp",
    };
    _ = try mlp.forward(&fx.bld, X);
    try std.testing.expect(fx.bld.hasParamNamed("mlp/gate_proj/weight"));
    try std.testing.expect(fx.bld.hasParamNamed("mlp/up_proj/weight"));
    try std.testing.expect(fx.bld.hasParamNamed("mlp/down_proj/weight"));

    // A child given its own name keeps it.
    const kept: nn.FeedForward = .{
        .fc1 = .{ .weight = try fx.ctx.fromF32(&[_]usize{ 2, 2 }, &[_]f32{ 3, 0, 0, 3 }), .name = "in" },
        .fc2 = .{ .weight = try fx.ctx.fromF32(&[_]usize{ 2, 2 }, &[_]f32{ 4, 0, 0, 4 }) },
        .name = "ffn",
    };
    _ = try kept.forward(&fx.bld, X);
    try std.testing.expect(fx.bld.hasParamNamed("ffn/in/weight"));
    try std.testing.expect(fx.bld.hasParamNamed("ffn/fc2/weight"));

    // An unnamed layer adds no path: its weight lands in the caller's scope, and its
    // ops under the same path.
    const s = try fx.bld.beginScope("block");
    const bare: nn.Linear = .{ .weight = try fx.ctx.fromF32(&[_]usize{ 2, 2 }, &[_]f32{ 2, 0, 0, 2 }) };
    const Y = try bare.forward(&fx.bld, X);
    fx.bld.endScope(s);
    try std.testing.expect(fx.bld.hasParamNamed("block/weight"));
    try std.testing.expect(std.mem.startsWith(u8, fx.bld.valueName(Y).?, "block/matmul#"));
}

test "api.nn: a layer called twice reads one weight" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const fc: nn.Linear = .{ .weight = try fx.ctx.fromF32(&[_]usize{ 2, 2 }, &[_]f32{ 2, 0, 0, 2 }), .name = "fc" };
    const X = try fx.bld.param(try fx.ctx.fromF32(&[_]usize{ 1, 2 }, &[_]f32{ 1, -1 }));
    const once = try fc.forward(&fx.bld, X);
    const weights = fx.bld.weights.count();
    const twice = try fc.forward(&fx.bld, once);
    try std.testing.expectEqual(weights, fx.bld.weights.count());

    var got: [2]f32 = undefined;
    try runOnce(fx, twice, &got);
    try std.testing.expectEqualSlices(f32, &.{ 4, -4 }, &got);
}

test "api.nn: two different weights under one name are refused, naming it" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const X = try fx.bld.input(.f32, &[_]usize{ 1, 2 });
    const a: nn.Linear = .{ .weight = try fx.ctx.fromF32(&[_]usize{ 2, 2 }, &[_]f32{ 1, 0, 0, 1 }) };
    const b: nn.Linear = .{ .weight = try fx.ctx.fromF32(&[_]usize{ 2, 2 }, &[_]f32{ 2, 0, 0, 2 }) };

    const diag = @import("../diagnostic.zig");
    diag.current().clear();
    _ = try a.forward(&fx.bld, X);
    // Two unnamed layers in one scope both want `weight`: an error, not `weight#1`.
    try std.testing.expectError(error.InvalidArgument, b.forward(&fx.bld, X));
    try std.testing.expectEqualStrings("WeightNameTaken", diag.current().code);
    try std.testing.expect(std.mem.indexOf(u8, diag.current().message(), "\"weight\"") != null);
}

// ------------------------------------------------------------ attention -----

test "api.nn: KVCache + Attention decode two steps against real history" {
    // A one-head, one-dim attention step. With identity projections and scale 1,
    // attention over a growing cache reduces to a softmax-weighted average of the
    // values seen so far, which is checkable by hand.
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const capacity: usize = 4;

    // A tokens-role input is what makes the runtime auto-feed positions,
    // cache_write_index and cache_visible_end; without one they stay zero and
    // nothing in the cache is ever visible.
    const Tokens = try fx.bld.name(try fx.bld.input(.i32, &[_]usize{ 1, 1 }), "tokens");
    const emb: nn.Embedding = .{
        .weight = try fx.ctx.fromF32(&[_]usize{ 4, 1 }, &[_]f32{ 1.0, 2.0, 3.0, 4.0 }),
        .name = "embed",
    };
    const X = try emb.forward(&fx.bld, Tokens); // [1, 1, 1]

    const Positions = try fx.bld.name(try fx.bld.input(.i32, &[_]usize{ 1, 1 }), "positions");
    const WriteIdx = try fx.bld.name(try fx.bld.input(.i32, &[_]usize{1}), "cache_write_index");
    const VisibleEnd = try fx.bld.name(try fx.bld.input(.i32, &[_]usize{1}), "cache_visible_end");

    var k_cache = try nn.KVCache.init(&fx.bld, 1, 1, 1, .{
        .name = "k_cache",
        .dtype = .f32,
        .capacity = capacity,
    });
    var v_cache = try nn.KVCache.init(&fx.bld, 1, 1, 1, .{
        .name = "v_cache",
        .dtype = .f32,
        .capacity = capacity,
    });

    const eye = try fx.ctx.fromF32(&[_]usize{ 1, 1 }, &[_]f32{1.0}); // [1,1] identity
    // One identity tensor, so all four projections read one weight.
    const attn: nn.Attention = .{
        .q_proj = .{ .weight = eye },
        .k_proj = .{ .weight = eye },
        .v_proj = .{ .weight = eye },
        .o_proj = .{ .weight = eye },
        .heads = 1,
        .kv_heads = 1,
        .head_dim = 1,
        .scale = 1.0,
        .name = "attn",
    };

    const proj = try attn.project(&fx.bld, X);
    // RoPE on a 1-wide head is a no-op numerically, but it exercises the plumbing.
    const rope: nn.RoPE = .{ .base_frequency = 10000.0 };
    const q = try rope.forward(&fx.bld, proj.q, Positions);

    // This layer owns its cache, so `project` produced K/V for it to append.
    const k_now = try fx.bld.name(try k_cache.append(&fx.bld, proj.k.?, WriteIdx), "next_k");
    const v_now = try fx.bld.name(try v_cache.append(&fx.bld, proj.v.?, WriteIdx), "next_v");
    const Y = try fx.bld.name(try attn.attend(&fx.bld, q, k_now, v_now, Positions, VisibleEnd), "y");

    // The aliased cache outputs must be compiled outputs — an alias is resolved by
    // output index, so `KVCache.outputRef()` has to appear here.
    var model = try fx.ctx.compile(&fx.bld, &[_]TensorRef{ Y, k_cache.outputRef(), v_cache.outputRef() }, .{
        .output_aliases = &[_]api.OutputAlias{ k_cache.alias(), v_cache.alias() },
        .input_roles = &[_]api.InputRoleDecl{
            .{ .input = Tokens, .kind = .tokens, .axis = 1 },
            .{ .input = Positions, .kind = .positions, .axis = 1 },
            .{ .input = WriteIdx, .kind = .cache_write_index },
            .{ .input = VisibleEnd, .kind = .cache_visible_end },
            k_cache.roleDecl(),
            v_cache.roleDecl(),
        },
    });
    defer model.deinit();
    var session = try model.createSession();
    defer session.deinit();

    // Token t embeds to t+1, so tokens 1/2/3 feed values 2/3/4.
    const step = struct {
        fn run(m: *api.Session, c: *api.Context, token: i32) !f32 {
            const tok = try c.from(&[_]usize{ 1, 1 }, &[_]i32{token});
            try m.run(&.{.{ .name = "tokens", .value = .{ .tensor = tok } }});
            var out: [1]f32 = undefined;
            try (try m.outputTensor("y")).read(&out);
            return out[0];
        }
    };

    // Step 1: only position 0 is visible, so the average is x0 itself.
    const y0 = try step.run(&session, &fx.ctx, 1);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), y0, 1e-5);

    // Step 2: q=3 attends over k=[2,3], v=[2,3] with logits [q*2, q*3] = [6, 9].
    const y1 = try step.run(&session, &fx.ctx, 2);
    // Softmax over [6, 9] weighting values [2, 3]. That step 2 sees k/v from step 1
    // at all is the proof the cache carried across runs.
    const w0: f32 = @exp(@as(f32, 6.0) - 9.0);
    const expected: f32 = (w0 * 2.0 + 1.0 * 3.0) / (w0 + 1.0);
    try std.testing.expectApproxEqAbs(expected, y1, 1e-4);

    // A third step must keep accumulating rather than overwrite slot 0.
    const y2 = try step.run(&session, &fx.ctx, 3);
    const e0: f32 = @exp(@as(f32, 4.0) * 2.0 - 16.0);
    const e1: f32 = @exp(@as(f32, 4.0) * 3.0 - 16.0);
    const want2: f32 = (e0 * 2.0 + e1 * 3.0 + 1.0 * 4.0) / (e0 + e1 + 1.0);
    try std.testing.expectApproxEqAbs(want2, y2, 1e-4);
}

test "api.nn: a reader layer attends over a cache another layer wrote" {
    // Gemma 4 shares one KV cache across a run of layers: the first projects K/V and
    // writes, the rest only project Q and attend over it. A reader layer therefore
    // has no K/V projections at all — omitting them from `Weights` is what says so.
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const eye = try fx.ctx.fromF32(&[_]usize{ 1, 1 }, &[_]f32{1.0});

    const writer: nn.Attention = .{
        .q_proj = .{ .weight = eye },
        .k_proj = .{ .weight = eye },
        .v_proj = .{ .weight = eye },
        .o_proj = .{ .weight = eye },
        .heads = 1,
        .kv_heads = 1,
        .head_dim = 1,
        .scale = 1.0,
        .name = "w",
    };
    const reader: nn.Attention = .{
        .q_proj = .{ .weight = eye },
        .o_proj = .{ .weight = eye },
        .heads = 1,
        .kv_heads = 1,
        .head_dim = 1,
        .scale = 1.0,
        .name = "r",
    };

    const X = try fx.bld.input(.f32, &[_]usize{ 1, 1, 1 });

    // The writer produces K/V to append; the reader produces Q only.
    const wp = try writer.project(&fx.bld, X);
    try std.testing.expect(wp.k != null and wp.v != null);

    const rp = try reader.project(&fx.bld, X);
    try std.testing.expect(rp.k == null and rp.v == null);

    // Both attend over the *writer's* cache — `attend` takes the caches as
    // arguments, which is why sharing needed no new plumbing.
    var k_cache = try nn.KVCache.init(&fx.bld, 1, 1, 1, .{ .dtype = .f32, .capacity = 4 });
    var v_cache = try nn.KVCache.init(&fx.bld, 1, 1, 1, .{ .dtype = .f32, .capacity = 4 });
    const idx = try fx.bld.input(.i32, &[_]usize{1});
    const k_now = try k_cache.append(&fx.bld, wp.k.?, idx);
    const v_now = try v_cache.append(&fx.bld, wp.v.?, idx);

    const positions = try fx.bld.input(.i32, &[_]usize{ 1, 1 });
    const visible = try fx.bld.input(.i32, &[_]usize{1});
    _ = try writer.attend(&fx.bld, wp.q, k_now, v_now, positions, visible);
    _ = try reader.attend(&fx.bld, rp.q, k_now, v_now, positions, visible);
}

test "api.nn: Attention rejects K without V" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const eye = try fx.ctx.fromF32(&[_]usize{ 1, 1 }, &[_]f32{1.0});
    // A layer that projects K but not V cannot fill a cache; catching it here beats
    // a confusing shape failure later.
    const attn: nn.Attention = .{
        .q_proj = .{ .weight = eye },
        .k_proj = .{ .weight = eye },
        .o_proj = .{ .weight = eye },
        .heads = 1,
        .kv_heads = 1,
        .head_dim = 1,
        .scale = 1.0,
    };
    try std.testing.expectError(error.InvalidArgument, attn.project(&fx.bld, try fx.bld.input(.f32, &[_]usize{ 1, 1, 1 })));
}

test "api.nn: Attention rejects head counts that are not a GQA multiple" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    const eye = try fx.ctx.fromF32(&[_]usize{ 1, 1 }, &[_]f32{1.0});
    // 3 query heads cannot be split across 2 KV heads.
    const attn: nn.Attention = .{
        .q_proj = .{ .weight = eye },
        .k_proj = .{ .weight = eye },
        .v_proj = .{ .weight = eye },
        .o_proj = .{ .weight = eye },
        .heads = 3,
        .kv_heads = 2,
        .head_dim = 1,
        .scale = 1.0,
    };
    try std.testing.expectError(error.InvalidArgument, attn.project(&fx.bld, try fx.bld.input(.f32, &[_]usize{ 1, 1, 1 })));
}

test "api.nn: KVCache append casts to the cache dtype" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);

    var cache = try nn.KVCache.init(&fx.bld, 1, 1, 4, .{ .dtype = .f16, .capacity = 8 });

    // `append` takes what `project` returns — `[batch, seq, kv_heads, head_dim]` —
    // and owns both halves of the difference from the store: it moves heads next to
    // batch and casts f32 down to the f16 cache, rather than silently mismatching.
    const idx = try fx.bld.input(.i32, &[_]usize{1});
    const kv = try fx.bld.input(.f32, &[_]usize{ 1, 1, 1, 4 });
    const appended = try cache.append(&fx.bld, kv, idx);
    try std.testing.expectEqual(types.DType.f16, fx.bld.dtypeOf(appended).?);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 8, 1, 4 }, fx.bld.knownShape(appended).?);

    // Cache layout passed in by mistake: `kv_heads` is not where it should be.
    var swapped = try nn.KVCache.init(&fx.bld, 1, 1, 4, .{ .dtype = .f16, .capacity = 8 });
    const wrong = try fx.bld.input(.f32, &[_]usize{ 1, 4, 1, 1 });
    try std.testing.expectError(error.ShapeMismatch, swapped.append(&fx.bld, wrong, idx));

    // Multi-head GQA uses the same projection-native layout.
    var multi = try nn.KVCache.init(&fx.bld, 1, 2, 4, .{ .dtype = .f16, .capacity = 8 });
    const kv2 = try fx.bld.input(.f32, &[_]usize{ 1, 3, 2, 4 });
    const appended2 = try multi.append(&fx.bld, kv2, idx);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 8, 2, 4 }, fx.bld.knownShape(appended2).?);

    // A capacity of zero has no valid interpretation.
    try std.testing.expectError(error.InvalidArgument, nn.KVCache.init(&fx.bld, 1, 1, 1, .{ .capacity = 0 }));
}

// ------------------------------------------------------------ round-trip ---

test "api.nn: export then load rebuilds the same model from its weight names" {
    // Layers write their paths, the package keeps them, and a rebuilt model reads
    // each weight back by the same path: the same layer literals, given loaded
    // tensors instead of authored ones.
    const allocator = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(std.testing.io, "nn_roundtrip.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);

    const x_vals = [_]f32{ 0.5, -1.5, 2.0, 0.25 };

    var want: [4]f32 = undefined;
    {
        const fx = try Fixture.init(allocator);
        defer fx.deinit(allocator);

        const fc: nn.Linear = .{
            .weight = try fx.ctx.fromF32(&[_]usize{ 4, 4 }, &[_]f32{
                1.0, 0.5,  -1.0, 0.25,
                0.0, 2.0,  0.5,  -1.0,
                0.5, -0.5, 1.0,  0.0,
                2.0, 1.0,  0.0,  0.5,
            }),
            .bias = try fx.ctx.fromF32(&[_]usize{4}, &[_]f32{ 0.1, -0.2, 0.3, 0.0 }),
            .name = "fc",
        };
        const norm: nn.RMSNorm = .{ .weight = try fx.ctx.fromF32(&[_]usize{4}, &[_]f32{ 1.5, 1.0, 0.5, 2.0 }), .name = "norm" };

        const X = try fx.bld.name(try fx.bld.input(.f32, &[_]usize{ 1, 4 }), "x");
        const Y = try fx.bld.name(try norm.forward(&fx.bld, try fc.forward(&fx.bld, X)), "y");
        try fx.ctx.exportModel(file, &fx.bld, &[_]api.NamedTensorRef{.{ .name = "y", .tensor = Y }}, .{});

        var model = try fx.ctx.compile(&fx.bld, &[_]TensorRef{Y}, .{});
        defer model.deinit();
        var session = try model.createSession();
        defer session.deinit();
        const given = try fx.ctx.fromF32(&[_]usize{ 1, 4 }, &x_vals);
        try session.run(&.{.{ .name = "x", .value = .{ .tensor = given } }});
        try (try session.outputTensor("y")).read(&want);
    }

    {
        const fx = try Fixture.init(allocator);
        defer fx.deinit(allocator);

        var weights = try fx.ctx.loadWeights(file, .{});
        defer weights.deinit();

        const fc: nn.Linear = .{
            .weight = try weights.initializerTensorByDebugName("fc/weight"),
            .bias = try weights.initializerTensorByDebugName("fc/bias"),
            .name = "fc",
        };
        const norm: nn.RMSNorm = .{ .weight = try weights.initializerTensorByDebugName("norm/weight"), .name = "norm" };

        const X = try fx.bld.name(try fx.bld.input(.f32, &[_]usize{ 1, 4 }), "x");
        const Y = try fx.bld.name(try norm.forward(&fx.bld, try fc.forward(&fx.bld, X)), "y");

        var model = try fx.ctx.compile(&fx.bld, &[_]TensorRef{Y}, .{});
        defer model.deinit();
        var session = try model.createSession();
        defer session.deinit();
        const given = try fx.ctx.fromF32(&[_]usize{ 1, 4 }, &x_vals);
        try session.run(&.{.{ .name = "x", .value = .{ .tensor = given } }});

        var got: [4]f32 = undefined;
        try (try session.outputTensor("y")).read(&got);
        for (want, 0..) |w, i| try std.testing.expectApproxEqAbs(w, got[i], 1e-6);
    }
}

// --------------------------------------------------------------- pooling ----

test "api.nn: Pool2D includes the partial final window in ceil mode" {
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);
    const values = [_]f32{ -1, -2, -3, -4, -5, -6, -7, -8, -9 };
    const x = try fx.bld.param(try fx.ctx.fromF32(&.{ 1, 3, 3, 1 }, &values));
    const pool: nn.Pool2D = .{ .kernel_h = 2, .kernel_w = 2, .ceil_mode = true };
    const y = try pool.forward(&fx.bld, x);
    var got: [4]f32 = undefined;
    try runOnce(fx, y, &got);
    try std.testing.expectEqualSlices(f32, &.{ -1, -3, -7, -9 }, &got);
}

test "api.nn: pooling format roundtrip and strict u16 node headers" {
    const package = @import("../storage/aion_file.zig");
    const allocator = std.testing.allocator;
    const fx = try Fixture.init(allocator);
    defer fx.deinit(allocator);
    const x = try fx.bld.name(try fx.bld.input(.f32, &.{ 1, 5, 7, 2 }), "x");
    const pool: nn.Pool2D = .{ .kernel_h = 2, .kernel_w = 3, .stride_h = 2, .stride_w = 2, .dilation_h = 2, .pad_top = 1, .pad_bottom = 1, .pad_left = 1, .pad_right = 1, .ceil_mode = true };
    const y = try pool.forward(&fx.bld, x);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(std.testing.io, "pool.aion", .{ .read = true, .truncate = true });
    defer file.close(std.testing.io);
    try fx.ctx.exportModel(file, &fx.bld, &.{.{ .name = "y", .tensor = y }}, .{});
    const bytes = try package.readAlloc(allocator, file);
    defer allocator.free(bytes);
    var parsed = try package.parse(allocator, bytes);
    defer parsed.deinit();
    try std.testing.expectEqualDeep(@import("../graph/window.zig").Pool2D{
        .kernel_h = 2,
        .kernel_w = 3,
        .stride_h = 2,
        .stride_w = 2,
        .dilation_h = 2,
        .pad_top = 1,
        .pad_bottom = 1,
        .pad_left = 1,
        .pad_right = 1,
        .ceil_mode = true,
    }, parsed.nodes[0].op.Pool2D);
    try std.testing.expectEqual(package_file.current_version, std.mem.readInt(u32, bytes[4..8], .little));
    for ([_]u32{ package_file.current_version - 1, package_file.current_version + 1 }) |version| {
        std.mem.writeInt(u32, bytes[4..8], version, .little);
        try std.testing.expectError(error.UnsupportedVersion, package.parse(allocator, bytes));
    }
    std.mem.writeInt(u32, bytes[4..8], package_file.current_version, .little);
    const sections = std.mem.readInt(u32, bytes[8..12], .little);
    const directory: usize = @intCast(std.mem.readInt(u64, bytes[16..24], .little));
    var node_offset: ?usize = null;
    for (0..sections) |i| {
        const d = directory + i * 24;
        if (std.mem.readInt(u32, bytes[d..][0..4], .little) == 4) {
            node_offset = @intCast(std.mem.readInt(u64, bytes[d + 8 ..][0..8], .little));
        }
    }
    const header = (node_offset orelse return error.TestUnexpectedResult) + 4;
    const tag = std.mem.readInt(u16, bytes[header..][0..2], .little);
    // Preserve the low byte: a reader accidentally using u8 would accept this.
    std.mem.writeInt(u16, bytes[header..][0..2], tag | 0x100, .little);
    try std.testing.expectError(error.InvalidFormat, package.parse(allocator, bytes));
    std.mem.writeInt(u16, bytes[header..][0..2], tag, .little);
    bytes[header + 2] = 1;
    try std.testing.expectError(error.InvalidFormat, package.parse(allocator, bytes));
}

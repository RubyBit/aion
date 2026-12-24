// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! The nn parity models, built with Zig's `api.nn` and exported to a folder.
//!
//! `models.py` and the Rust `nn_parity` example build the same models with the
//! same weights; `check.py` requires all three folders to hold identical files.
//! Change one, change all three.
//!
//!     zig build nn-parity -- OUT_DIR
const std = @import("std");
const aion = @import("aion");

const api = aion.api;
const nn = api.nn;
const Builder = api.Builder;
const Tensor = api.Tensor;
const TensorRef = api.TensorRef;
const Named = api.NamedTensorRef;

const Model = struct {
    outputs: []const Named,
    aliases: []const api.OutputAlias = &.{},
    roles: []const api.InputRoleDecl = &.{},
};

/// `((i * 7 + seed * 13) % 23 - 11) / 16` for flat index `i`: exact in f32.
fn w(ctx: *api.Context, seed: i64, shape: []const usize) !Tensor {
    var n: usize = 1;
    for (shape) |d| n *= d;
    const vals = try std.heap.page_allocator.alloc(f32, n);
    defer std.heap.page_allocator.free(vals);
    for (vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@mod(@as(i64, @intCast(i)) * 7 + seed * 13, 23) - 11)) / 16.0;
    return ctx.fromF32(shape, vals);
}

fn input(bld: *Builder, name: []const u8, dtype: nn.DType, shape: []const usize) !TensorRef {
    return bld.name(try bld.input(dtype, shape), name);
}

fn mlp(ctx: *api.Context, bld: *Builder, a: std.mem.Allocator) !Model {
    const x = try input(bld, "x", .f32, &.{ 2, 8 });
    const ffn: nn.FeedForward = .{
        .fc1 = .{ .weight = try w(ctx, 1, &.{ 16, 8 }), .bias = try w(ctx, 2, &.{16}) },
        .fc2 = .{ .weight = try w(ctx, 3, &.{ 8, 16 }) },
        .act = .gelu,
        .name = "ffn",
    };
    const norm: nn.RMSNorm = .{ .weight = try w(ctx, 4, &.{8}), .name = "norm" };
    const res: nn.Residual(nn.Linear) = .{ .body = .{ .weight = try w(ctx, 5, &.{ 8, 8 }) }, .scale = 0.5, .name = "res" };
    const head: nn.Sequential(struct { nn.Linear, nn.Activation, nn.Linear }) = .{
        .layers = .{ .{ .weight = try w(ctx, 6, &.{ 8, 8 }) }, .{ .kind = .relu }, .{ .weight = try w(ctx, 7, &.{ 4, 8 }) } },
        .name = "head",
    };
    const h = try res.forward(bld, try norm.forward(bld, try ffn.forward(bld, x)));
    return .{ .outputs = try a.dupe(Named, &.{ .{ .name = "y", .tensor = h }, .{ .name = "logits", .tensor = try head.forward(bld, h) } }) };
}

fn attn(ctx: *api.Context, bld: *Builder, a: std.mem.Allocator) !Model {
    const x = try bld.input(.f32, &.{ 1, 4, 16 });
    try bld.symbolicDim(x, 1, "seq");
    _ = try bld.name(x, "x");
    const positions = try bld.input(.i32, &.{ 1, 4 });
    try bld.symbolicDim(positions, 1, "seq");
    _ = try bld.name(positions, "positions");
    const write_index = try input(bld, "write_index", .i32, &.{1});
    const visible_end = try input(bld, "visible_end", .i32, &.{1});
    const layer: nn.Attention = .{
        .q_proj = .{ .weight = try w(ctx, 11, &.{ 16, 16 }) },
        .o_proj = .{ .weight = try w(ctx, 12, &.{ 16, 16 }) },
        .k_proj = .{ .weight = try w(ctx, 13, &.{ 8, 16 }) },
        .v_proj = .{ .weight = try w(ctx, 14, &.{ 8, 16 }) },
        .heads = 4,
        .kv_heads = 2,
        .head_dim = 4,
        .scale = 0.5,
        .name = "attn",
    };
    const p = try layer.project(bld, x);
    const rope: nn.RoPE = .{};
    const q = try rope.forward(bld, p.q, positions);
    const k = try rope.forward(bld, p.k.?, positions);
    var k_cache = try nn.KVCache.init(bld, 1, 2, 4, .{ .name = "k_cache", .capacity = 8 });
    var v_cache = try nn.KVCache.init(bld, 1, 2, 4, .{ .name = "v_cache", .capacity = 8 });
    const keys = try k_cache.append(bld, k, write_index);
    const values = try v_cache.append(bld, p.v.?, write_index);
    const y = try layer.attend(bld, q, keys, values, positions, visible_end);
    return .{
        .outputs = try a.dupe(Named, &.{
            .{ .name = "y", .tensor = y },
            .{ .name = "k_cache_out", .tensor = k_cache.outputRef() },
            .{ .name = "v_cache_out", .tensor = v_cache.outputRef() },
        }),
        .aliases = try a.dupe(api.OutputAlias, &.{ k_cache.alias(), v_cache.alias() }),
        .roles = try a.dupe(api.InputRoleDecl, &.{ k_cache.roleDecl(), v_cache.roleDecl() }),
    };
}

fn conv(ctx: *api.Context, bld: *Builder, a: std.mem.Allocator) !Model {
    const x = try input(bld, "x", .f32, &.{ 1, 12, 4 });
    const c1 = try (nn.Conv1D{ .weight = try w(ctx, 21, &.{ 3, 4, 8 }), .bias = try w(ctx, 22, &.{8}), .name = "conv" }).causal();
    var h = try bld.unary(.silu, try c1.forward(bld, x));
    var dw = try (nn.Conv1D{ .weight = try w(ctx, 23, &.{ 3, 1, 8 }), .name = "dw" }).depthwise();
    dw.pad_left = 1;
    dw.pad_right = 1;
    h = try dw.forward(bld, h);
    h = try (nn.LayerNorm{ .weight = try w(ctx, 24, &.{8}), .bias = try w(ctx, 25, &.{8}), .name = "ln" }).forward(bld, h);
    const y = try (nn.GLU{ .proj = .{ .weight = try w(ctx, 26, &.{ 8, 8 }) }, .name = "glu" }).forward(bld, h);
    const image = try input(bld, "image", .f32, &.{ 1, 6, 6, 2 });
    const c2: nn.Conv2D = .{
        .weight = try w(ctx, 27, &.{ 3, 3, 2, 4 }),
        .bias = try w(ctx, 28, &.{4}),
        .pad_top = 1,
        .pad_bottom = 1,
        .pad_left = 1,
        .pad_right = 1,
        .name = "conv2d",
    };
    const pooled = try (nn.Pool2D{ .kernel_h = 2, .kernel_w = 2 }).forward(bld, try bld.unary(.relu, try c2.forward(bld, image)));
    return .{ .outputs = try a.dupe(Named, &.{ .{ .name = "y", .tensor = y }, .{ .name = "pooled", .tensor = pooled } }) };
}

fn lstm(ctx: *api.Context, bld: *Builder, a: std.mem.Allocator) !Model {
    const x = try input(bld, "x", .f32, &.{ 1, 4 });
    const h = try input(bld, "h", .f32, &.{ 1, 8 });
    const c = try input(bld, "c", .f32, &.{ 1, 8 });
    const cell: nn.LSTMCell = .{
        .weight_ih = try w(ctx, 31, &.{ 4, 32 }),
        .weight_hh = try w(ctx, 32, &.{ 8, 32 }),
        .bias_ih = try w(ctx, 33, &.{32}),
        .bias_hh = try w(ctx, 34, &.{32}),
        .name = "lstm",
        .dtype = .q8_0,
    };
    const s = try cell.forward(bld, x, h, c);
    return .{ .outputs = try a.dupe(Named, &.{ .{ .name = "h_out", .tensor = s.h }, .{ .name = "c_out", .tensor = s.c } }) };
}

fn quant(ctx: *api.Context, bld: *Builder, a: std.mem.Allocator) !Model {
    const ids = try input(bld, "ids", .i32, &.{ 1, 3 });
    const table = try w(ctx, 41, &.{ 16, 32 });
    var h = try nn.scale(bld, try (nn.Embedding{ .weight = table, .dtype = .q8_0, .name = "embed" }).forward(bld, ids), 2.0);
    const mlp_block: nn.GatedMLP = .{
        .gate_proj = .{ .weight = try w(ctx, 42, &.{ 64, 32 }), .dtype = .q8_0 },
        .up_proj = .{ .weight = try w(ctx, 43, &.{ 64, 32 }), .dtype = .q8_0 },
        .down_proj = .{ .weight = try w(ctx, 44, &.{ 32, 64 }), .dtype = .q8_0 },
        .name = "mlp",
    };
    h = try bld.add(h, try mlp_block.forward(bld, h));
    h = try (nn.RMSNorm{ .normalized_shape = &.{32}, .name = "final_norm" }).forward(bld, h);
    // Tied: the embedding's tensor, so one table.
    const logits = try (nn.Linear{ .weight = table, .dtype = .q8_0, .name = "lm_head" }).forward(bld, h);
    return .{ .outputs = try a.dupe(Named, &.{.{ .name = "logits", .tensor = try nn.softcap(bld, logits, 30.0) }}) };
}

fn relpos(ctx: *api.Context, bld: *Builder, a: std.mem.Allocator) !Model {
    const x = try input(bld, "x", .f32, &.{ 1, 5, 8 });
    const mask = try input(bld, "mask", .f32, &.{ 5, 5 });
    const layer: nn.RelPosSelfAttention = .{
        .q_proj = .{ .weight = try w(ctx, 51, &.{ 8, 8 }) },
        .k_proj = .{ .weight = try w(ctx, 52, &.{ 8, 8 }) },
        .v_proj = .{ .weight = try w(ctx, 53, &.{ 8, 8 }) },
        .o_proj = .{ .weight = try w(ctx, 54, &.{ 8, 8 }) },
        .pos_emb = try w(ctx, 55, &.{ 2, 4, 9 }),
        .pos_bias_u = try w(ctx, 56, &.{ 2, 4 }),
        .pos_bias_v = try w(ctx, 57, &.{ 2, 4 }),
        .scale = 0.5,
        .name = "self_attn",
    };
    return .{ .outputs = try a.dupe(Named, &.{.{ .name = "y", .tensor = try layer.forward(bld, x, mask) }}) };
}

const models = .{
    .{ "mlp", mlp },
    .{ "attn", attn },
    .{ "conv", conv },
    .{ "lstm", lstm },
    .{ "quant", quant },
    .{ "relpos", relpos },
};

pub fn main(init: std.process.Init.Minimal) !void {
    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var args = try init.args.iterateAllocator(arena);
    _ = args.next();
    const out_dir = args.next() orelse {
        std.debug.print("usage: nn-parity OUT_DIR\n", .{});
        std.process.exit(2);
    };

    var io_backend: std.Io.Threaded = .init_single_threaded;
    const io = io_backend.io();
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    var ctx = try api.Context.initCpu(std.heap.page_allocator, .{ .thread_count = 1 });
    defer ctx.deinit();
    inline for (models) |m| {
        var bld = ctx.builder();
        defer bld.deinit();
        const model = try m[1](&ctx, &bld, arena);
        const path = try std.fs.path.join(arena, &.{ out_dir, m[0] ++ ".aion" });
        try ctx.exportModelPath(path, &bld, model.outputs, .{ .output_aliases = model.aliases, .input_roles = model.roles });
    }
}

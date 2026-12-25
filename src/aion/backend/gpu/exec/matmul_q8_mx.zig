// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
//! A q8_0 GEMM on the device's 8x8 f32 matrix tiles that dequantizes B as it
//! goes (kernels/matmul_q8_mx.wgsl), for `lanes32x16` weights: what a prefill or a
//! streaming chunk takes wherever the device has the tiles, instead of
//! dequantizing the whole weight into scratch and multiplying that.
//!
//! The `coopLoad`/`coopLoadT`/`coopStore` choices below follow naga 29's inverted
//! Metal layout and must be swapped when moving to wgpu >= 30
//! (gfx-rs/wgpu#9451): see the note at the top of matmul_q8_mx.wgsl.

const std = @import("std");
const types = @import("../../types.zig");
const wgpu = @import("../wgpu.zig");
const pipelines = @import("../pipelines.zig");
const context = @import("../context.zig");
const template = @import("../wgsl_template.zig");
const autotune = @import("../autotune.zig");
const backend_mod = @import("../../backend.zig");
const Params = @import("matmul_nt.zig").Params;

const c = wgpu.c;
const Ctx = context.Ctx;
const Frame = @import("../frame.zig").Frame;
const ExecuteProgramError = backend_mod.ExecuteProgramError;

const TILE: u32 = 8;
const BK: u32 = 32;
const block_order: types.QuantBlockOrder = .lanes32x16;

/// One block shape: `bm x bn` of C per workgroup, `sgm x sgn` of it per SIMD group.
pub const Config = struct {
    bm: u32,
    bn: u32,
    sgm: u32,
    sgn: u32,

    fn threads(cfg: Config) u32 {
        return (cfg.bm / cfg.sgm) * (cfg.bn / cfg.sgn) * 32;
    }
};

/// The menu: the largest block, whose staging serves the most tiles, and short ones that
/// cut a small product into more workgroups. Measured on an M5 (N 1..4096, M 2..512, K
/// 1024..4096): 64 x 64 wins from `LARGE_GRID` up, by up to 25%, and below it 16 x 32
/// nearly always does, in half the time where N or M is a block or two; the other two
/// take what is left (8 rows of a wide weight; a grid just under `LARGE_GRID`).
pub const configs = [_]Config{
    .{ .bm = 64, .bn = 64, .sgm = 32, .sgn = 32 },
    .{ .bm = 16, .bn = 32, .sgm = 8, .sgn = 32 },
    .{ .bm = 8, .bn = 32, .sgm = 8, .sgn = 32 },
    .{ .bm = 32, .bn = 32, .sgm = 16, .sgn = 32 },
};

/// Workgroups of the largest block from which it always wins, so nothing is timed.
const LARGE_GRID: u32 = 32;

/// Whether `cfg` is worth timing for `batch` products `p`: the largest block where it
/// fits whole (the last one slides back), a short one unless the largest is sure to win.
fn eligibleConfig(cfg: Config, p: Params, batch: u32) bool {
    if (cfg.bn == block_order.groupRows()) {
        const largest = configs[0];
        const grid = @as(u64, context.ceilDiv(p.n, largest.bn)) * context.ceilDiv(p.m, largest.bm) * batch;
        return p.m < largest.bm or grid < LARGE_GRID;
    }
    return p.m >= cfg.bm and block_order.wholeGroups(p.n) >= cfg.bn;
}

/// Record `batch` products on the config fastest for their shape, timed on the device
/// the first time the shape is seen. `bufs`/`sizes` are A, B, C.
pub fn record(ctx: Ctx, frame: *Frame, bufs: [3]c.WGPUBuffer, sizes: [3]u64, params: Params, batch: u32) ExecuteProgramError!void {
    const Cand = struct {
        ctx: Ctx,
        bufs: [3]c.WGPUBuffer,
        sizes: [3]u64,
        params: Params,
        batch: u32,

        pub fn eligible(t: @This(), idx: usize) bool {
            return eligibleConfig(configs[idx], t.params, t.batch);
        }
        pub fn record(t: @This(), idx: usize, f: *Frame) ExecuteProgramError!void {
            return recordConfig(t.ctx, f, idx, t.bufs, t.sizes, t.params, t.batch);
        }
    };
    const cand: Cand = .{ .ctx = ctx, .bufs = bufs, .sizes = sizes, .params = params, .batch = batch };
    // A trial reruns the product on the real C, which beta != 0 would accumulate
    // into: that takes the first config that fits, untimed.
    const idx = if (params.beta != 0.0)
        for (0..configs.len) |i| {
            if (cand.eligible(i)) break i;
        } else null
    else
        try ctx.tune.pick(ctx, frame, .of(.gemm_q8_mx, .{ autotune.sizeClass(params.m), params.n, params.k, autotune.sizeClass(batch) }), configs.len, cand);
    return recordConfig(ctx, frame, idx orelse return error.Unsupported, bufs, sizes, params, batch);
}

fn recordConfig(ctx: Ctx, frame: *Frame, idx: usize, bufs: [3]c.WGPUBuffer, sizes: [3]u64, params: Params, batch: u32) ExecuteProgramError!void {
    const built = try ctx.pipes.get(kernels[idx], "gemm_q8");
    try frame.recordCompute(built, &bufs, &sizes, std.mem.asBytes(&params), .{
        context.ceilDiv(params.n, configs[idx].bn),
        context.ceilDiv(params.m, configs[idx].bm),
        batch,
    });
}

const kernels = blk: {
    var out: [configs.len]pipelines.KernelDesc = undefined;
    for (configs, 0..) |cfg, i| out[i] = .{
        .name = std.fmt.comptimePrint("matmul_q8_mx_{d}x{d}_{d}x{d}", .{ cfg.bm, cfg.bn, cfg.sgm, cfg.sgn }),
        .wgsl = source(cfg),
    };
    break :blk out;
};

/// A SIMD group's share is `sgm/8 x sgn/8` tiles; a block of K is 4 tiles deep.
fn source(comptime cfg: Config) []const u8 {
    @setEvalBranchQuota(10_000_000);
    if (cfg.bm % cfg.sgm != 0 or cfg.bn % cfg.sgn != 0) @compileError("a block is whole SIMD-group shares");
    if (cfg.sgm % TILE != 0 or cfg.sgn % TILE != 0) @compileError("a share is whole tiles");
    if (cfg.bn % 32 != 0) @compileError("B is staged in groups of 32 rows");
    const ti = cfg.sgm / TILE;
    const tj = cfg.sgn / TILE;
    var s: []const u8 = @embedFile("../kernels/matmul_q8_mx.wgsl");
    s = template.fill(s, "consts", &.{
        std.fmt.comptimePrint("const BM: u32 = {d}u;", .{cfg.bm}),
        std.fmt.comptimePrint("const BN: u32 = {d}u;", .{cfg.bn}),
        std.fmt.comptimePrint("const SGM: u32 = {d}u;", .{cfg.sgm}),
        std.fmt.comptimePrint("const SGN: u32 = {d}u;", .{cfg.sgn}),
        std.fmt.comptimePrint("const THREADS: u32 = {d}u;", .{cfg.threads()}),
        std.fmt.comptimePrint("const SH: u32 = {d}u;", .{@max((cfg.bm + cfg.bn) * BK, cfg.bm * cfg.bn)}),
    });
    var acc: []const []const u8 = &.{};
    var store: []const []const u8 = &.{};
    var tiles: []const []const u8 = &.{};
    for (0..ti) |i| for (0..tj) |j| {
        acc = acc ++ .{std.fmt.comptimePrint("var c{d}{d} = coop_mat8x8<f32, C>();", .{ i, j })};
        store = store ++ .{std.fmt.comptimePrint("coopStore(c{d}{d}, &sh[(sm + {d}u) * BN + sn + {d}u], BN);", .{ i, j, i * TILE, j * TILE })};
    };
    for (0..BK / TILE) |kk| {
        // A tiles from rows of A; B tiles from rows of B, which are their columns.
        tiles = tiles ++ .{"{"};
        tiles = tiles ++ template.each(ti, TILE, std.fmt.comptimePrint("let a{{0d}} = coopLoad<coop_mat8x8<f32, A>>(&sh[(sm + {{1d}}u) * BK + {d}u], BK);", .{kk * TILE}));
        tiles = tiles ++ template.each(tj, TILE, std.fmt.comptimePrint("let b{{0d}} = coopLoadT<coop_mat8x8<f32, B>>(&sh[B_AT + (sn + {{1d}}u) * BK + {d}u], BK);", .{kk * TILE}));
        for (0..ti) |i| for (0..tj) |j| {
            tiles = tiles ++ .{std.fmt.comptimePrint("c{d}{d} = coopMultiplyAdd(a{d}, b{d}, c{d}{d});", .{ i, j, i, j, i, j })};
        };
        tiles = tiles ++ .{"}"};
    }
    s = template.fill(s, "acc_decl", acc);
    s = template.fill(s, "store_acc", store);
    s = template.fill(s, "tiles", tiles);
    return s;
}

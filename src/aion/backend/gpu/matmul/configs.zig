// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
//! The matmul autotune menu: tuning policy, separate from the codegen mechanism
//! in `codegen.zig`. The executor benchmarks the eligible configs on-device and
//! caches the fastest per problem shape.

const std = @import("std");
const codegen = @import("codegen.zig");
const MatmulConfig = codegen.MatmulConfig;
const matrix = MatmulConfig.matrixTiles;

// TODO: prune these menus to the configs that win somewhere. Every config costs
// a pipeline compile and a timed trial per new shape class at first use. On an
// M5, matrix tiles won all 64 f32 NT shapes swept (M 32..2048, N/K 512..4096),
// so most thread-tiled configs only matter on devices without f32 matrix tiles
// (NVIDIA, Vulkan/D3D12 generally). Decide from AION_GPU_TRACE "chose" counts
// on the M5 and an RTX 4080, over real model shapes, small streaming models
// (Nemotron) and large ones (Gemma decode and prefill) alike, keeping one
// scalar config and whatever each device picks. The 512-thread 256x128 configs
// (commented out below until wgpu 30) belong in that decision too.

/// Config menu — thread-tiled register-blocked GEMM only (the one kernel family
/// measured competitive on this hardware). Always keep a scalar (non-vec4) config
/// so every shape has an eligible fallback when vec4 stride alignment fails.
/// `_db` = double-buffered. `_nb` (`bounds_check = false`) variants are admitted
/// only when the executor proves every dim is a whole number of blocks.
pub const configs = [_]MatmulConfig{
    // Baseline square blocks.
    .{ .bm = 128, .bn = 128, .bk = 8, .tm = 8, .tn = 8, .vec4_load = false },
    .{ .bm = 128, .bn = 128, .bk = 8, .tm = 8, .tn = 8, .vec4_load = true },
    .{ .bm = 128, .bn = 128, .bk = 16, .tm = 8, .tn = 8, .vec4_load = true },
    .{ .bm = 128, .bn = 128, .bk = 16, .tm = 8, .tn = 8, .vec4_load = true, .double_buffer = true },

    // The 16x4 register tile measured well on NVIDIA through Naga/SPIR-V.
    .{ .bm = 128, .bn = 128, .bk = 16, .tm = 16, .tn = 4, .vec4_load = true, .double_buffer = true },
    .{ .bm = 128, .bn = 128, .bk = 16, .tm = 16, .tn = 4, .vec4_load = true, .double_buffer = true, .bounds_check = false },

    // Smaller blocks: useful fallback / occupancy alternatives.
    .{ .bm = 64, .bn = 64, .bk = 8, .tm = 4, .tn = 4, .vec4_load = true },
    .{ .bm = 64, .bn = 64, .bk = 16, .tm = 4, .tn = 4, .vec4_load = true },
    .{ .bm = 64, .bn = 64, .bk = 32, .tm = 4, .tn = 4, .vec4_load = true },
    .{ .bm = 64, .bn = 64, .bk = 32, .tm = 4, .tn = 4, .vec4_load = true, .double_buffer = true },

    // Rectangular blocks: these were strong on the 4080 laptop WebGPU path.
    .{ .bm = 128, .bn = 64, .bk = 16, .tm = 8, .tn = 4, .vec4_load = true },
    .{ .bm = 128, .bn = 64, .bk = 16, .tm = 8, .tn = 4, .vec4_load = true, .double_buffer = true },
    .{ .bm = 64, .bn = 128, .bk = 16, .tm = 4, .tn = 8, .vec4_load = true },
    .{ .bm = 128, .bn = 256, .bk = 8, .tm = 8, .tn = 16, .vec4_load = true, .double_buffer = true },
    .{ .bm = 256, .bn = 64, .bk = 8, .tm = 8, .tn = 8, .vec4_load = true, .double_buffer = true },
    .{ .bm = 64, .bn = 256, .bk = 8, .tm = 8, .tn = 8, .vec4_load = true, .double_buffer = true },
    // Out until wgpu 30, like its `rows_configs` twin below: 512 threads over
    // Metal's per-pipeline threadgroup cap on the macOS CI runners' GPU.
    // .{ .bm = 256, .bn = 128, .bk = 16, .tm = 16, .tn = 4, .vec4_load = true, .double_buffer = true },

    // Matrix tiles, on devices with the units. Last, so a menu's first configs
    // stay the ones every device and shape can run.
    matrix(32, 32, .{}),
    matrix(32, 64, .{}),
    matrix(64, 32, .{}),
    matrix(8, 32, .{}),
};

/// The same GEMM over a B stored as rows, `[N, K]` (a `MatMulNT`'s f32 weight), so
/// it runs without a transposed copy. The shapes that lead the GEMM menu, and a
/// scalar config for rows that are not 16-byte aligned.
pub const rows_configs = [_]MatmulConfig{
    .{ .bm = 128, .bn = 128, .bk = 8, .tm = 8, .tn = 8, .vec4_load = false, .b_rows = true },
    .{ .bm = 128, .bn = 128, .bk = 16, .tm = 8, .tn = 8, .vec4_load = true, .b_rows = true },
    .{ .bm = 128, .bn = 128, .bk = 16, .tm = 8, .tn = 8, .vec4_load = true, .double_buffer = true, .b_rows = true },
    .{ .bm = 128, .bn = 128, .bk = 16, .tm = 16, .tn = 4, .vec4_load = true, .double_buffer = true, .b_rows = true },
    .{ .bm = 64, .bn = 64, .bk = 16, .tm = 4, .tn = 4, .vec4_load = true, .b_rows = true },
    .{ .bm = 64, .bn = 64, .bk = 32, .tm = 4, .tn = 4, .vec4_load = true, .double_buffer = true, .b_rows = true },
    .{ .bm = 128, .bn = 64, .bk = 16, .tm = 8, .tn = 4, .vec4_load = true, .double_buffer = true, .b_rows = true },
    .{ .bm = 64, .bn = 128, .bk = 16, .tm = 4, .tn = 8, .vec4_load = true, .b_rows = true },
    // Out until wgpu 30: at 512 threads and 64 accumulators a thread, it exceeds
    // the Metal pipeline's threadgroup cap on the macOS CI runners' paravirtual
    // GPU, which then skips it silently (and so times it fastest). naga 29 does not
    // pass the workgroup size to the Metal compiler; wgpu 30 does
    // (gfx-rs/wgpu#9327). It won no shape on an M5 (64 swept, matrix tiles win).
    // .{ .bm = 256, .bn = 128, .bk = 16, .tm = 16, .tn = 4, .vec4_load = true, .double_buffer = true, .b_rows = true },

    matrix(32, 32, .{ .b_rows = true }),
    matrix(32, 64, .{ .b_rows = true }),
    matrix(64, 32, .{ .b_rows = true }),
    matrix(8, 32, .{ .b_rows = true }),
};

/// Implicit-GEMM conv menu. The same register-blocked kernel, with A gathered
/// from the activation instead of read as a matrix, so the blocks that work for
/// a GEMM work here; `bn` is picked against the output-channel count, which for
/// a conv is usually 64-512. A scalar config keeps a fallback when the weight
/// row is not 16-byte aligned.
pub const conv_configs = [_]MatmulConfig{
    .{ .kind = .conv, .bm = 128, .bn = 128, .bk = 16, .tm = 8, .tn = 8, .vec4_load = true, .double_buffer = true },
    .{ .kind = .conv, .bm = 128, .bn = 64, .bk = 16, .tm = 8, .tn = 4, .vec4_load = true, .double_buffer = true },
    .{ .kind = .conv, .bm = 64, .bn = 64, .bk = 16, .tm = 4, .tn = 4, .vec4_load = true },
    .{ .kind = .conv, .bm = 64, .bn = 64, .bk = 16, .tm = 4, .tn = 4, .vec4_load = false },

    matrix(32, 32, .{ .kind = .conv }),
    matrix(32, 64, .{ .kind = .conv }),
    matrix(64, 32, .{ .kind = .conv }),
};

/// Render every menu config's WGSL into `arena` (called once at backend init). The
/// config set is comptime, so `codegen.gen` still specializes/validates per config;
/// only the WGSL string is built at runtime. Returns an arena-owned slice.
pub fn generate(arena: std.mem.Allocator) []const codegen.Generated {
    var arr = arena.alloc(codegen.Generated, configs.len) catch @panic("codegen: OOM");
    inline for (configs, 0..) |cfg, i| arr[i] = codegen.gen(arena, cfg);
    return arr;
}

/// The rows-B menu's WGSL, rendered alongside the GEMM menu at backend init.
pub fn generateRows(arena: std.mem.Allocator) []const codegen.Generated {
    var arr = arena.alloc(codegen.Generated, rows_configs.len) catch @panic("codegen: OOM");
    inline for (rows_configs, 0..) |cfg, i| arr[i] = codegen.gen(arena, cfg);
    return arr;
}

/// The conv menu's WGSL, rendered alongside the GEMM menu at backend init.
pub fn generateConv(arena: std.mem.Allocator) []const codegen.Generated {
    var arr = arena.alloc(codegen.Generated, conv_configs.len) catch @panic("codegen: OOM");
    inline for (conv_configs, 0..) |cfg, i| arr[i] = codegen.gen(arena, cfg);
    return arr;
}

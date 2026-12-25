// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
//! `C = alpha * A @ B^T + beta * C` against a q8_0 B, on SME outer products.
//!
//! One `smopa` adds the byte dots of 16 rows of A with 16 rows of B, four bytes deep,
//! into a ZA tile, so a q8 block of 32 takes eight for a 16x16 tile of C. Measured on
//! an M5 P-core: 620 GMAC/s against 200 for `matmul_nt_q`'s `sdot` sweep.
//!
//! It reads B in the order the `sdot` sweep does, so a weight is stored once for both,
//! and scales each block in the same steps, so both give the same bits.

const std = @import("std");
const types = @import("../../types.zig");
const simd = @import("simd.zig");
const q8_dot = @import("q8_dot.zig");
const matmul_nt = @import("matmul_nt.zig");
const matmul_nt_q = @import("matmul_nt_q.zig");
const matmul_sme = @import("matmul_sme.zig");

const BackendError = types.BackendError;
const MatMulParams = types.MatMulParams;
const Q8Kernel = matmul_nt.Q8Kernel;
const BLOCK_ELEMS = q8_dot.Q8_0_BLOCK_ELEMS;

pub const compiledFor = matmul_sme.compiledFor;

/// The order of B's blocks the kernel reads.
pub const BLOCK_ORDER: types.QuantBlockOrder = .lanes4;
const GROUP = BLOCK_ORDER.groupRows();

/// Rows and columns of C in one ZA tile.
const TILE = matmul_sme.SVL;

/// Fewest rows worth a tile, which costs the same however few it holds: more than half.
/// At half, four threads sharing one SME unit were 7% slower than with `sdot`.
const MIN_ROWS = TILE / 2 + 1;

/// Fewest multiply-adds worth a thread's turn on the SME unit. Taking it up costs about
/// 1.4 us on an M5 however little follows, which this many earn back.
const MIN_WORK = 1 << 20;

/// Whether `m x n` products come out faster here than on the `sdot` kernel, with `work`
/// multiply-adds in all for each thread.
pub fn pays(m: usize, n: usize, work: usize) bool {
    return m >= MIN_ROWS and n >= TILE and work >= MIN_WORK;
}

/// `TILE` rows of A over one q8 block: per four bytes of depth a vector holding every
/// row's four, then a vector of the rows' scales.
const PanelBlock = extern struct {
    quants: [BLOCK_ELEMS / 4][TILE]f32,
    scales: [TILE]f32,
};

/// The SME kernel, with `few` (`matmul_nt_q`'s, for the same block order) taking the
/// rows left over when they are too few for a tile, and every row if the CPU's
/// streaming vectors are not the width this is written for.
pub fn kernel(comptime few: Q8Kernel) Q8Kernel {
    return .{
        .row_tile = TILE,
        .col_tile = TILE,
        .prepare = struct {
            fn prepare(out: []u8, a_bytes: []const u8, lda: usize, rows: usize, k: usize) BackendError!void {
                if (!fillsTile(rows)) return few.prepare(out, a_bytes, lda, rows, k);
                const a = simd.bytesAsSliceConstUnaligned(f32, a_bytes);
                const blocks = k / BLOCK_ELEMS;
                if (a.len < (rows - 1) * lda + k or out.len < blocks * @sizeOf(PanelBlock)) return BackendError.InvalidArgument;
                const panel: [*]align(1) PanelBlock = @ptrCast(out.ptr);
                for (panel[0..blocks], 0..) |*block, kb| {
                    var quants: [TILE][BLOCK_ELEMS]i8 = undefined;
                    var turned: PanelBlock = .{ .quants = undefined, .scales = @splat(0) };
                    for (0..rows) |r| turned.scales[r] = q8_dot.quantizeABlock(a.ptr + r * lda + kb * BLOCK_ELEMS, &quants[r]);
                    // Four int8s move as one f32, untouched.
                    simd.transposeRowsIntoPanel(f32, TILE, @ptrCast(&turned.quants), BLOCK_ELEMS / 4, rows, @ptrCast(&quants), BLOCK_ELEMS / 4, 0);
                    block.* = turned;
                }
            }
        }.prepare,
        .run = struct {
            fn run(params: MatMulParams, c_bytes: []u8, a_bytes: []const u8, b_bytes: []const u8) BackendError!void {
                const g = try matmul_nt_q.Geometry.of(BLOCK_ORDER, params, c_bytes, a_bytes, b_bytes) orelse return;
                const left = params.m % TILE;
                const tiled = if (!fillsTile(TILE)) 0 else if (fillsTile(left)) params.m else params.m - left;
                if (tiled > 0) sweep(params, g, tiled, a_bytes.ptr, b_bytes.ptr);
                if (tiled == params.m) return;
                var rest = params;
                rest.m -= tiled;
                return few.run(rest, c_bytes[tiled * g.ldc * @sizeOf(f32) ..], a_bytes[tiled * g.a_stride ..], b_bytes);
            }
        }.run,
    };
}

/// Whether a tile of `rows` rows is a panel for `smopa` or left to the `few` kernel.
fn fillsTile(rows: usize) bool {
    return rows >= MIN_ROWS and matmul_sme.usable();
}

/// The first `rows` rows of C, a column of tiles at a time.
fn sweep(params: MatMulParams, g: matmul_nt_q.Geometry, rows: usize, a: [*]const u8, b: [*]const u8) void {
    @setRuntimeSafety(false);
    const group_bytes = g.blocks * GROUP * types.QuantBlockOrder.BLOCK_BYTES;
    const last_group = (params.n - 1) / GROUP;
    const plain = params.alpha == 1.0 and params.beta == 0.0;
    var j: usize = 0;
    while (j < params.n) : (j += TILE) {
        const cols = @min(TILE, params.n - j);
        // Past the last group any will do: C has no column for it.
        var groups: [TILE / GROUP][*]const u8 = undefined;
        for (&groups, 0..) |*group, i| group.* = b + @min(j / GROUP + i, last_group) * group_bytes;
        var i: usize = 0;
        while (i < rows) : (i += TILE) {
            const tile_rows = @min(TILE, rows - i);
            const panel = a + i * g.a_stride;
            const c = g.c[i * g.ldc + j ..];
            if (plain) {
                tile(panel, groups, g.blocks, c.ptr, g.ldc, tile_rows, cols);
                continue;
            }
            var sums: [TILE * TILE]f32 = undefined;
            tile(panel, groups, g.blocks, &sums, TILE, tile_rows, cols);
            for (0..tile_rows) |r| {
                for (c[r * g.ldc ..][0..cols], sums[r * TILE ..][0..cols]) |*x, sum| {
                    x.* = if (params.beta == 0.0) params.alpha * sum else params.alpha * sum + params.beta * x.*;
                }
            }
        }
    }
}

/// One tile of C, `rows x cols`, over all of K.
///
/// ZA's four tiles are the running sum (za1), one block's scales (za2, itself an outer
/// product), and the dots of two blocks (za0 and za3): one is folded into the sum
/// while the next fills. `smopa`s into one tile wait on each other and reads of ZA
/// take a different unit, so in turns they would each leave the other idle: 455
/// GMAC/s against 620.
fn tile(panel: [*]const u8, groups: [TILE / GROUP][*]const u8, blocks: usize, c: [*]align(1) f32, ldc: usize, rows: usize, cols: usize) void {
    // z0-z7: B's block, regrouped from four rows a vector to sixteen, z28 its scales.
    // z16-z23: A's block, z29 its scales.
    const load =
        \\ ldr d28, [x11], #8
        \\ ldr d29, [x13], #8
        \\ ldr d30, [x14], #8
        \\ ldr d31, [x16], #8
        \\ zip { z28.d - z31.d }, { z28.d - z31.d }
        \\ uunpklo z28.s, z28.h
        \\ fcvt z28.s, p0/m, z28.h
        \\ ldr z0, [x11]
        \\ ldr z4, [x11, #1, mul vl]
        \\ ldr z1, [x13]
        \\ ldr z5, [x13, #1, mul vl]
        \\ ldr z2, [x14]
        \\ ldr z6, [x14, #1, mul vl]
        \\ ldr z3, [x16]
        \\ ldr z7, [x16, #1, mul vl]
        \\ add x11, x11, #128
        \\ add x13, x13, #128
        \\ add x14, x14, #128
        \\ add x16, x16, #128
        \\ zip { z0.q - z3.q }, { z0.q - z3.q }
        \\ zip { z4.q - z7.q }, { z4.q - z7.q }
        \\ ld1b { z16.b - z19.b }, pn9/z, [x10]
        \\ ld1b { z20.b - z23.b }, pn9/z, [x10, #4, mul vl]
        \\ ldr z29, [x10, #8, mul vl]
        \\ add x10, x10, #576
        \\
    ;
    comptime std.debug.assert(@sizeOf(PanelBlock) == 576 and GROUP * BLOCK_ELEMS == 128);
    asm volatile (
        \\ smstart
        \\ ptrue p0.s
        \\ ptrue p1.b
        \\ ptrue pn9.b
        \\ whilelt p2.s, xzr, %[cols]
        \\ zero { za }
        \\ mov w8, #0
        \\ mov w9, #8
        \\ mov x10, %[a]
        \\ mov x11, %[b0]
        \\ mov x13, %[b1]
        \\ mov x14, %[b2]
        \\ mov x16, %[b3]
        \\ mov x15, %[blocks]
        \\
    ++ load ++ dots(0, 0, 8) ++ scales ++
        \\ subs x15, x15, #1
        \\ b.eq 3f
        \\1:
        \\
    ++ load ++ fold(0, 3) ++
        \\ subs x15, x15, #1
        \\ b.eq 4f
        \\
    ++ load ++ fold(3, 0) ++
        \\ subs x15, x15, #1
        \\ b.ne 1b
        \\3:
        \\
    ++ fold(0, null) ++
        \\ b 5f
        \\4:
        \\
    ++ fold(3, null) ++
        \\5:
        \\ mov x12, #0
        \\ mov x11, %[c]
        \\6:
        \\ mova z0.s, p0/m, za1h.s[w12, 0]
        \\ st1w { z0.s }, p2, [x11]
        \\ add x11, x11, %[ldc]
        \\ add x12, x12, #1
        \\ cmp x12, %[rows]
        \\ b.ne 6b
        \\ smstop
        :
        : [a] "r" (panel),
          [b0] "r" (groups[0]),
          [b1] "r" (groups[1]),
          [b2] "r" (groups[2]),
          [b3] "r" (groups[3]),
          [blocks] "r" (blocks),
          [c] "r" (c),
          [ldc] "r" (ldc * @sizeOf(f32)),
          [rows] "r" (rows),
          [cols] "r" (cols),
        : matmul_sme.streaming_clobbers);
}

/// The loaded block's scales, every row's times every column's.
const scales = " fmopa za2.s, p1/m, p1/m, z29.s, z28.s\n";

/// Outer products `[from, to)` of the loaded block's eight, into tile `za`.
fn dots(comptime za: usize, comptime from: usize, comptime to: usize) []const u8 {
    comptime var text: []const u8 = "";
    inline for (from..to) |j| text = text ++ std.fmt.comptimePrint(" smopa za{d}.s, p1/m, p1/m, z{d}.b, z{d}.b\n", .{ za, 16 + j, j });
    return text;
}

/// `za1 += float(dots in tile cur) * za2`, clearing both, around the loaded block's
/// outer products into tile `next` and its scales.
fn fold(comptime cur: usize, comptime next: ?usize) []const u8 {
    comptime var text: []const u8 = "";
    inline for (0..4) |i| {
        // Four rows at a time: `za.d[w, o, vgx4]` is rows i, i + 4, i + 8 and i + 12 of
        // tile `o % 4`. The registers alternate, so a step need not wait on the last.
        const at = .{ .w = if (i < 2) "w8" else "w9", .row = 4 * (i % 2) };
        const z: usize = if (i % 2 == 0) 8 else 24;
        text = text ++ (if (next) |za| dots(za, 2 * i, 2 * i + 1) else "") ++ std.fmt.comptimePrint(
            \\ mova {{ z{[s]d}.d - z{[s3]d}.d }}, za.d[{[w]s}, {[scale]d}, vgx4]
            \\ mova {{ z12.d - z15.d }}, za.d[{[w]s}, {[dot]d}, vgx4]
            \\
        , .{ .s = z, .s3 = z + 3, .w = at.w, .scale = at.row + 2, .dot = at.row + cur }) ++
            (if (i == 3) (if (cur == 0) " zero { za0.s, za2.s }\n" else " zero { za2.s, za3.s }\n") else "") ++
            (if (next) |za| dots(za, 2 * i + 1, 2 * i + 2) else "") ++ std.fmt.comptimePrint(
            \\ scvtf {{ z12.s - z15.s }}, {{ z12.s - z15.s }}
            \\ fmla za.s[{[w]s}, {[sum]d}, vgx4], {{ z12.s - z15.s }}, {{ z{[s]d}.s - z{[s3]d}.s }}
            \\
        , .{ .s = z, .s3 = z + 3, .w = at.w, .sum = at.row + 1 });
    }
    return text ++ (if (next != null) scales else "");
}

// Bit for bit, since both kernels multiply integers and scale them in the same steps:
// whole tiles and part-filled ones, rows left to the `sdot` kernel, one block and an
// odd or even number of them, and C both overwritten and added to.
test "matmul_q8_sme: gives the sdot kernel's bits at every shape" {
    if (comptime !compiledFor()) return error.SkipZigTest;
    if (!matmul_sme.usable()) return error.SkipZigTest;
    const testing = std.testing;
    const few = comptime matmul_nt_q.Kernel(.{ .lanes = 4, .nr = 8, .dot_enc = .sdot }).matmulNtQ8_0(BLOCK_ORDER);
    const sme = comptime kernel(few);

    const M = 40;
    const N = 35;
    const K = 160;
    const LDA = K + 3;
    const LDC = N + 2;
    var prng = std.Random.DefaultPrng.init(11);
    const random = prng.random();
    var a: [M * LDA]f32 = undefined;
    for (&a) |*x| x.* = random.floatNorm(f32);
    @memset(a[LDA..][0..32], 0.0); // a block whose scale is zero
    const Prepared = [matmul_nt_q.preparedBytes(std.mem.alignForward(usize, M, TILE), K)]u8;
    var prepared: [2]Prepared align(32) = undefined;
    var b: [BLOCK_ORDER.wholeGroups(N) * (K / BLOCK_ELEMS) * types.QuantBlockOrder.BLOCK_BYTES]u8 = undefined;

    for ([_]usize{ 32, 64, 96, 160 }) |k| for ([_]usize{ 1, 15, 16, 17, N }) |n| {
        const blocks = k / BLOCK_ELEMS;
        for (0..BLOCK_ORDER.wholeGroups(n)) |row| for (0..blocks) |kb| {
            var block: [types.QuantBlockOrder.BLOCK_BYTES]u8 = undefined;
            random.bytes(&block);
            std.mem.writeInt(u16, block[0..2], @bitCast(@as(f16, @floatCast(random.float(f32) * 0.01))), .little);
            BLOCK_ORDER.storeBlock(&b, blocks, row, kb, &block);
        };
        for ([_]usize{ 1, 8, 9, 16, 19, 25, 32, M }) |m| for ([_][2]f32{ .{ 1.0, 0.0 }, .{ 0.7, 0.0 }, .{ 1.0, 1.0 }, .{ -1.3, 0.4 } }) |scale| {
            const params: MatMulParams = .{ .m = m, .n = n, .k = k, .ldc = LDC, .alpha = scale[0], .beta = scale[1] };
            var c: [2][M * LDC]f32 = @splat(@splat(0.25));
            for ([_]Q8Kernel{ few, sme }, &prepared, &c) |kern, *rows, *out| {
                var r: usize = 0;
                while (r < m) : (r += kern.row_tile) {
                    const at = matmul_nt_q.preparedBytes(r, k);
                    try kern.prepare(rows[at..], std.mem.sliceAsBytes(a[r * LDA ..]), LDA, @min(kern.row_tile, m - r), k);
                }
                try kern.run(params, std.mem.sliceAsBytes(out), rows, &b);
            }
            // Whole arrays: nothing outside the `m x n` block is touched.
            try testing.expectEqualSlices(u32, @ptrCast(&c[0]), @ptrCast(&c[1]));
        };
    };
}

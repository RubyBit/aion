// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! The byte dots q8_0 products run on, and the activation prepared for them.
//!
//! An activation is quantized a block of 32 at a time to int8, with a scale of
//! `max|a| / 127`, so a block's product is an integer dot times the two scales:
//! `Σ a·b = a_scale · b_scale · Σ a_i8·b_i8`. `DotEnc` names the instruction that
//! computes it; the kernels over it are `matmul_nt_q.zig`'s.

const std = @import("std");
const builtin = @import("builtin");
const simd = @import("simd.zig");

pub const Q8_0_BLOCK_ELEMS: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34; // 2-byte f16 scale + 32 i8

/// Byte-dot instruction selection:
///   * `.vex`  — x86 AVX-VNNI (`{vex} vpdpbusd`), runs on Alder/Raptor Lake.
///   * `.evex` — x86 AVX-512-VNNI (`vpdpbusd`).
///   * `.avx2` — x86 AVX2 without VNNI (`vpmaddubsw` + `vpmaddwd`), signed×signed.
///   * `.sdot` — aarch64 FEAT_DotProd (`sdot`), signed×signed.
///   * `.portable` — scalar, signed semantics (matches `.sdot`); for tests / any CPU.
pub const DotEnc = enum { vex, evex, avx2, sdot, portable };

/// True for encodings whose dot is unsigned×signed (x86 VPDPBUSD needs an unsigned
/// first operand). Those require the `+128` bias on activations and a `-128·Σb`
/// correction; signed dots (SDOT / portable) need neither.
pub fn encNeedsBias(comptime enc: DotEnc) bool {
    return enc == .vex or enc == .evex;
}

/// Whether this build can both emit and execute `enc`: the compile target has the
/// instructions, and the assembler can encode them (the self-hosted x86 backend
/// cannot encode the byte dots at all). Comptime, so a test of a dot the host lacks
/// is never compiled; its asm would #UD.
pub fn runsHere(comptime enc: DotEnc) bool {
    const f = builtin.cpu.features;
    const x86 = builtin.cpu.arch == .x86_64 and builtin.zig_backend != .stage2_x86_64;
    return switch (enc) {
        .portable => true,
        .avx2 => x86 and std.Target.x86.featureSetHas(f, .avx2),
        // VEX-encoded `vpdpbusd` #UDs without AVX-VNNI, even where AVX-512-VNNI exists.
        .vex => x86 and std.Target.x86.featureSetHas(f, .avxvnni),
        .evex => x86 and std.Target.x86.featureSetHas(f, .avx512vnni) and std.Target.x86.featureSetHas(f, .avx512vl),
        .sdot => builtin.cpu.arch.isAarch64() and std.Target.aarch64.featureSetHas(f, .dotprod),
    };
}

/// Every byte dot that `runsHere`, for kernel tests to sweep.
pub const runnable_encs: []const DotEnc = blk: {
    var list: []const DotEnc = &.{};
    for (std.enums.values(DotEnc)) |enc| {
        if (runsHere(enc)) list = list ++ &[_]DotEnc{enc};
    }
    break :blk list;
};

/// Computes, per output lane j: `acc[j] += Σ_{kk=0..3} a[j*4+kk] · b[j*4+kk]`.
///
/// Activations `a` are SIGNED i8. For the unsigned×signed x86 instruction we bias
/// to u8 internally (`a_i8 + 128`, i.e. `^0x80`); the caller then subtracts
/// `128·Σb` once per block (see `encNeedsBias`). SDOT/portable are signed and need
/// no bias/correction.
pub inline fn dotI8(
    comptime enc: DotEnc,
    acc: @Vector(8, i32),
    a: @Vector(32, i8),
    b: @Vector(32, i8),
) @Vector(8, i32) {
    switch (enc) {
        .vex => {
            const u: @Vector(32, u8) = @as(@Vector(32, u8), @bitCast(a)) ^ @as(@Vector(32, u8), @splat(0x80));
            return asm (
                \\{vex} vpdpbusd %[s], %[u], %[acc]
                : [acc] "=x" (-> @Vector(8, i32)),
                : [u] "x" (u),
                  [s] "x" (b),
                  [acc0] "0" (acc),
            );
        },
        .evex => {
            const u: @Vector(32, u8) = @as(@Vector(32, u8), @bitCast(a)) ^ @as(@Vector(32, u8), @splat(0x80));
            return asm (
                \\vpdpbusd %[s], %[u], %[acc]
                : [acc] "=x" (-> @Vector(8, i32)),
                : [u] "x" (u),
                  [s] "x" (b),
                  [acc0] "0" (acc),
            );
        },
        .avx2 => {
            // The weight's sign moves onto `a`, so the unsigned x signed byte multiply
            // sees |b| (a -128 read as 128) and the pairs fold to fours. Exact while
            // `a` stays within ±127, which a quantized activation does.
            const ub = asm ("vpabsb %[b], %[out]"
                : [out] "=x" (-> @Vector(32, u8)),
                : [b] "x" (b),
            );
            const sa = asm ("vpsignb %[b], %[a], %[out]"
                : [out] "=x" (-> @Vector(32, i8)),
                : [a] "x" (a),
                  [b] "x" (b),
            );
            const pairs = asm ("vpmaddubsw %[s], %[u], %[out]"
                : [out] "=x" (-> @Vector(16, i16)),
                : [u] "x" (ub),
                  [s] "x" (sa),
            );
            const quads = asm ("vpmaddwd %[ones], %[p], %[out]"
                : [out] "=x" (-> @Vector(8, i32)),
                : [p] "x" (pairs),
                  [ones] "x" (@as(@Vector(16, i16), @splat(1))),
            );
            return acc + quads;
        },
        .sdot => return dotSdot(acc, a, b),
        .portable => {
            var r = acc;
            inline for (0..8) |j| {
                var s: i32 = 0;
                inline for (0..4) |kk| s += @as(i32, a[j * 4 + kk]) * @as(i32, b[j * 4 + kk]);
                r[j] += s;
            }
            return r;
        },
    }
}

/// aarch64 `sdot Vd.4s, Vn.16b, Vm.16b`: signed int8 grouped-by-4 dot into 4 i32.
inline fn sdot4(acc: @Vector(4, i32), a: @Vector(16, i8), b: @Vector(16, i8)) @Vector(4, i32) {
    return asm (
        \\sdot %[acc].4s, %[a].16b, %[b].16b
        : [acc] "=w" (-> @Vector(4, i32)),
        : [a] "w" (a),
          [b] "w" (b),
          [acc0] "0" (acc),
    );
}

/// Two SDOTs cover the 8-lane / 32-byte tile the broadcast-A layout uses.
inline fn dotSdot(acc: @Vector(8, i32), a: @Vector(32, i8), b: @Vector(32, i8)) @Vector(8, i32) {
    const aa: [32]i8 = a;
    const bb: [32]i8 = b;
    const acc_arr: [8]i32 = acc;
    const lo = sdot4(acc_arr[0..4].*, aa[0..16].*, bb[0..16].*);
    const hi = sdot4(acc_arr[4..8].*, aa[16..32].*, bb[16..32].*);
    var out: [8]i32 = undefined;
    out[0..4].* = lo;
    out[4..8].* = hi;
    return out;
}

/// Quantize one K block (32 f32) to signed i8 in [-127,127]; returns the block scale.
/// (The x86 unsigned×signed dot re-biases to u8 internally; SDOT uses these directly.)
/// In vectors, not a loop: LLVM leaves the round-and-clamp loop scalar, at nearly five
/// times the cost, which few columns of a weight can hide.
pub inline fn quantizeABlock(a_blk: [*]align(1) const f32, out_i8: [*]i8) f32 {
    const V = @Vector(Q8_0_BLOCK_ELEMS, f32);
    const a: V = simd.load(V, a_blk);
    const amax = @reduce(.Max, @abs(a));
    if (amax == 0.0) {
        @memset(out_i8[0..Q8_0_BLOCK_ELEMS], 0);
        return 0.0;
    }
    const limit: V = @splat(127.0);
    const q = @min(@max(@round(a * @as(V, @splat(127.0 / amax))), -limit), limit);
    out_i8[0..Q8_0_BLOCK_ELEMS].* = @as(@Vector(Q8_0_BLOCK_ELEMS, i8), @intFromFloat(q));
    return amax / 127.0;
}

/// One q8 block's dot, folded to four lanes.
///
/// A block dot's eight lanes get summed by the caller anyway, so folding them
/// here halves everything that follows it — the widen to f32, the scale, the
/// accumulate — which is most of the work a q8 matvec does per block. On SDOT
/// the fold is free: both halves accumulate into the same register.
pub inline fn dotI8Narrow(
    comptime enc: DotEnc,
    acc: @Vector(4, i32),
    a: @Vector(32, i8),
    b: @Vector(32, i8),
) @Vector(4, i32) {
    if (comptime enc == .sdot) {
        const aa: [32]i8 = a;
        const bb: [32]i8 = b;
        return sdot4(sdot4(acc, aa[0..16].*, bb[0..16].*), aa[16..32].*, bb[16..32].*);
    }
    // Callers pass the weight first here; the AVX2 dot needs the activation first.
    const wide: [8]i32 = if (comptime enc == .avx2) dotI8(enc, @splat(0), b, a) else dotI8(enc, @splat(0), a, b);
    return acc + @as(@Vector(4, i32), wide[0..4].*) + @as(@Vector(4, i32), wide[4..8].*);
}

/// One activation block prepared for `dotI8`: the 32 int8s, their f32 scale, then
/// an i32 `128 * sum(int8s)`. The last is what an unsigned x signed dot (`vpdpbusd`
/// with the weight as the unsigned side) adds to the block's total, so kernels take
/// it back with one load instead of re-summing the block's bytes on every read
/// (which Zig 0.18 compiles to ~100 scalar extract/insert instructions).
pub const PREP_BLOCK_BYTES: usize = PREP_CORRECTION_OFFSET + @sizeOf(i32);
const PREP_CORRECTION_OFFSET: usize = Q8_0_BLOCK_ELEMS + @sizeOf(f32);

/// Quantize `blocks` K blocks of one activation row into consecutive slots.
pub inline fn prepareARow(out: [*]u8, a_row: [*]align(1) const f32, blocks: usize) void {
    for (0..blocks) |kb| {
        const slot = out + kb * PREP_BLOCK_BYTES;
        const scale: *align(1) f32 = @ptrCast(slot + Q8_0_BLOCK_ELEMS);
        scale.* = quantizeABlock(a_row + kb * Q8_0_BLOCK_ELEMS, @ptrCast(slot));
        const q: @Vector(Q8_0_BLOCK_ELEMS, i8) = simd.load(@Vector(Q8_0_BLOCK_ELEMS, i8), slot);
        const sum: i32 = @reduce(.Add, @as(@Vector(Q8_0_BLOCK_ELEMS, i32), q));
        @as(*align(1) i32, @ptrCast(slot + PREP_CORRECTION_OFFSET)).* = 128 * sum;
    }
}

/// A prepared slot's scale.
pub inline fn slotScale(slot: [*]const u8) f32 {
    return @as(*align(1) const f32, @ptrCast(slot + Q8_0_BLOCK_ELEMS)).*;
}

/// A prepared slot's stored `128 * sum(a)`.
pub inline fn slotCorrection(slot: [*]const u8) i32 {
    return @as(*align(1) const i32, @ptrCast(slot + PREP_CORRECTION_OFFSET)).*;
}

/// The correction to subtract from a `dotI8Narrow` against a prepared slot: the
/// stored `128 * sum(a)` in lane 0, since the four lanes of a block's dot are only
/// ever summed. Signed dots (SDOT, portable) need none, so this folds to zero.
pub inline fn slotCorrectionNarrow(comptime enc: DotEnc, slot: [*]const u8) @Vector(4, i32) {
    if (comptime !encNeedsBias(enc)) return @splat(0);
    return .{ slotCorrection(slot), 0, 0, 0 };
}

const testing = std.testing;

test "vnni dotI8: vex (unsigned×signed, +128 bias) matches portable signed after de-bias" {
    if (comptime !runsHere(.vex)) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(0xABCDEF);
    const rnd = prng.random();
    var iter: usize = 0;
    while (iter < 256) : (iter += 1) {
        var a: [32]i8 = undefined;
        var b: [32]i8 = undefined;
        for (&a) |*x| x.* = @bitCast(rnd.int(u8));
        for (&b) |*x| x.* = @bitCast(rnd.int(u8));
        const va: @Vector(32, i8) = a;
        const vb: @Vector(32, i8) = b;
        const zero: @Vector(8, i32) = @splat(0);
        // vex result carries the +128·Σb bias per lane; subtract it to compare to signed.
        const r_vex = dotI8(.vex, zero, va, vb);
        const r_port = dotI8(.portable, zero, va, vb);
        var sumb: @Vector(8, i32) = @splat(0);
        inline for (0..8) |j| {
            var s: i32 = 0;
            inline for (0..4) |kk| s += @as(i32, b[j * 4 + kk]);
            sumb[j] = s;
        }
        const debiased = r_vex - @as(@Vector(8, i32), @splat(128)) * sumb;
        try testing.expect(@reduce(.And, debiased == r_port));
    }
}

// The AVX2 dot is exact only while the activation stays within ±127, so the
// weights here span all of i8, -128 included, and the activations the quantizer's range.
test "avx2 dotI8 matches portable, in both operand orders" {
    if (comptime !(builtin.cpu.arch.isX86() and std.Target.x86.featureSetHas(builtin.cpu.features, .avx2))) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(0xA2A2);
    const rnd = prng.random();
    for (0..256) |_| {
        var act: [32]i8 = undefined;
        var w: [32]i8 = undefined;
        for (&act) |*x| x.* = rnd.intRangeAtMost(i8, -127, 127);
        for (&w) |*x| x.* = @bitCast(rnd.int(u8));
        w[0] = -128;
        const zero: @Vector(8, i32) = @splat(0);
        try testing.expect(@reduce(.And, dotI8(.avx2, zero, act, w) == dotI8(.portable, zero, act, w)));
        const narrow_zero: @Vector(4, i32) = @splat(0);
        try testing.expect(@reduce(.And, dotI8Narrow(.avx2, narrow_zero, w, act) == dotI8Narrow(.portable, narrow_zero, w, act)));
    }
}

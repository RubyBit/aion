// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const fast_math = @import("fast_math.zig");

/// One position's rotation pairs, held while every head reuses them.
///
/// The angles depend on the position alone, so computing them per head repeated
/// a transcendental 36 times over for a 32-head layer. Chunked so the table is a
/// fixed stack cost whatever the head width.
const TABLE_PAIRS: usize = 64;

const Rotation = struct {
    cos: [TABLE_PAIRS]f32 = undefined,
    sin: [TABLE_PAIRS]f32 = undefined,

    /// Fills `n` pairs from `freq`, returning the frequency the next chunk starts at.
    fn fill(self: *Rotation, pos: f32, freq: f32, freq_step: f32, n: usize) f32 {
        var f: f32 = freq;
        for (0..n) |i| {
            const sc: fast_math.SinCosF32 = fast_math.sinCosFastF32(pos * f);
            self.cos[i] = sc.cos;
            self.sin[i] = sc.sin;
            f *= freq_step;
        }
        return f;
    }
};

/// Rotate each position's run of `x`, `[heads, head_dim]`, into `out`: the first
/// `rope_pairs` pairs `(i, head_dim / 2 + i)` by the position's angles, the rest copied.
pub fn run(
    comptime T: type,
    out: []align(1) T,
    x: []align(1) const T,
    positions: []align(1) const i32,
    head_dim: usize,
    rope_pairs: usize,
    freq_step: f32,
    scale_factor: f32,
) void {
    const pairs_total = head_dim / 2;
    const run_len = out.len / positions.len;
    for (positions, 0..) |position, p| {
        const out_run = out[p * run_len ..][0..run_len];
        const x_run = x[p * run_len ..][0..run_len];
        @memcpy(out_run, x_run);

        const pos: f32 = @floatFromInt(position);
        var rot: Rotation = .{};
        var freq: f32 = scale_factor;
        var pair0: usize = 0;
        while (pair0 < rope_pairs) : (pair0 += TABLE_PAIRS) {
            const n: usize = @min(TABLE_PAIRS, rope_pairs - pair0);
            freq = rot.fill(pos, freq, freq_step, n);

            var head: usize = 0;
            while (head < run_len) : (head += head_dim) {
                const x_row = x_run[head..][0..head_dim];
                const out_row = out_run[head..][0..head_dim];
                for (0..n) |i| {
                    const xl: f32 = @floatCast(x_row[pair0 + i]);
                    const xr: f32 = @floatCast(x_row[pairs_total + pair0 + i]);
                    out_row[pair0 + i] = @floatCast(xl * rot.cos[i] - xr * rot.sin[i]);
                    out_row[pairs_total + pair0 + i] = @floatCast(xl * rot.sin[i] + xr * rot.cos[i]);
                }
            }
        }
    }
}

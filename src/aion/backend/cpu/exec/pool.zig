// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");
const ts = @import("../../../runtime/tensor_store.zig");
const exe = @import("../../../runtime/executable.zig");
const thread_pool = @import("../../../runtime/thread_pool.zig");
const Error = @import("../../backend.zig").ExecuteProgramError;
const window = @import("../../../graph/window.zig");
const exec_utils = @import("utils.zig");

pub fn exec(
    pool: ?*thread_pool.ThreadPool,
    thread_count: usize,
    s: exe.StepPool2D,
    store: ts.TensorStore,
) Error!void {
    const meta = try store.meta(s.x);
    const out = try store.meta(s.out);
    const shape = s.opts.output(meta.shape) catch return error.InvalidArgument;
    if (!std.mem.eql(usize, &shape, out.shape) or out.dtype != meta.dtype) return error.InvalidArgument;
    switch (meta.dtype) {
        .f32 => try run(f32, pool, thread_count, s, store, meta, out),
        .f16 => try run(f16, pool, thread_count, s, store, meta, out),
        else => return error.Unsupported,
    }
}

/// NHWC pooling: an output row `(b, h)` is independent of every other. A pixel takes
/// its channels some vectors at a time, and folds every tap of those in registers.
fn Rows(comptime T: type) type {
    return struct {
        opts: window.Pool2D,
        in_shape: [4]usize,
        out_shape: [4]usize,
        x: []align(1) const T,
        y: []align(1) T,

        const Self = @This();

        fn call(self: *Self, start: usize, end: usize, _: usize) Error!void {
            for (start..end) |row| switch (self.opts.kind) {
                .max => self.runRow(true, row),
                .avg, .avg_unpadded => self.runRow(false, row),
            };
        }

        fn runRow(self: *Self, comptime max: bool, row: usize) void {
            // A max is one of the elements; a sum of f16s needs more than f16 holds.
            const Acc = if (max) T else f32;
            const lanes = std.simd.suggestVectorLength(Acc) orelse 1;
            const p = self.opts;
            const h_out = self.out_shape[1];
            const w_out = self.out_shape[2];
            const c = self.out_shape[3];
            const w_in = self.in_shape[2];
            const image = self.x[row / h_out * self.in_shape[1] * w_in * c ..];
            const th: window.Taps = .at(row % h_out, self.in_shape[1], p.kernel_h, p.stride_h, p.dilation_h, p.pad_top, p.pad_bottom);
            for (0..w_out) |w| {
                const tw: window.Taps = .at(w, w_in, p.kernel_w, p.stride_w, p.dilation_w, p.pad_left, p.pad_right);
                const count = if (p.kind == .avg) th.padded * tw.padded else th.len * tw.len;
                const dst = self.y[(row * w_out + w) * c ..][0..c];
                // A window that misses the input averages to zero.
                const scale = 1.0 / @as(f32, @floatFromInt(@max(count, 1)));
                var c0: usize = 0;
                inline for (.{ 4 * lanes, lanes, 1 }) |n| {
                    while (c0 + n <= c) : (c0 += n) {
                        var acc: @Vector(n, Acc) = @splat(if (max) -std.math.inf(Acc) else 0.0);
                        for (0..th.len) |kh| for (0..tw.len) |kw| {
                            const at = ((th.first + kh * p.dilation_h) * w_in + tw.first + kw * p.dilation_w) * c + c0;
                            const v: @Vector(n, Acc) = @as(@Vector(n, T), image[at..][0..n].*);
                            // `v > acc` is false for a NaN, which must win.
                            acc = if (max) @select(Acc, (v != v) | (v > acc), v, acc) else acc + v;
                        };
                        if (!max) acc *= @splat(scale);
                        dst[c0..][0..n].* = @as(@Vector(n, T), @floatCast(acc));
                    }
                }
            }
        }
    };
}

fn run(
    comptime T: type,
    pool: ?*thread_pool.ThreadPool,
    thread_count: usize,
    s: exe.StepPool2D,
    store: ts.TensorStore,
    meta: ts.TensorMeta,
    out: ts.TensorMeta,
) Error!void {
    const x = try store.acquireConst(s.x);
    defer store.releaseConst(x.token);
    const y = try store.acquireMut(s.out);
    defer store.releaseMut(y.token);

    var rows: Rows(T) = .{
        .opts = s.opts,
        .in_shape = meta.shape[0..4].*,
        .out_shape = out.shape[0..4].*,
        .x = std.mem.bytesAsSlice(T, x.bytes),
        .y = std.mem.bytesAsSlice(T, y.bytes),
    };
    // A row reads every tap of every output pixel it folds.
    const row_bytes = out.shape[2] * out.shape[3] * s.opts.kernel_h * s.opts.kernel_w * @sizeOf(T);
    try exec_utils.parallelRange(Error, pool, thread_count, out.shape[0] * out.shape[1], row_bytes, &rows, Rows(T).call);
}

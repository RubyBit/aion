// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! View materializations (`View` steps) on the CPU: slices, permutations and
//! padding.
//!
//! Output rows (runs of the innermost axis) split across the pool. A row whose
//! source is contiguous is one copy with any padding filled around it; otherwise
//! it gathers element by element. When the two innermost axes are swapped (a
//! transpose), rows would read a column each, so that case moves square tiles
//! instead, keeping both sides in cache.

const std = @import("std");
const backend_mod = @import("../../backend.zig");
const types = @import("../../types.zig");
const thread_pool = @import("../../../runtime/thread_pool.zig");
const tensor_store = @import("../../../runtime/tensor_store.zig");
const exec_utils = @import("utils.zig");
const executable = @import("../../../runtime/executable.zig");

const BackendError = types.BackendError;
const ExecuteProgramError = backend_mod.ExecuteProgramError;
const StepView = executable.StepView;

/// Side of the square tiles a transpose moves.
const tile: usize = 32;

pub fn execView(
    pool: ?*thread_pool.ThreadPool,
    thread_count: usize,
    s: *const StepView,
    store: tensor_store.TensorStore,
) ExecuteProgramError!void {
    const dst = try store.acquireMut(s.dst);
    defer store.releaseMut(dst.token);
    const src = try store.acquireConst(s.src);
    defer store.releaseConst(src.token);
    // Elements are moved as bits, so only their width matters.
    return switch (dst.dtype) {
        .f32, .i32 => run(u32, pool, thread_count, s, dst.bytes, src.bytes),
        .f16 => run(u16, pool, thread_count, s, dst.bytes, src.bytes),
        .i8 => run(u8, pool, thread_count, s, dst.bytes, src.bytes),
        else => BackendError.InvalidArgument,
    };
}

fn run(comptime T: type, pool: ?*thread_pool.ThreadPool, thread_count: usize, s: *const StepView, dst_bytes: []u8, src_bytes: []const u8) ExecuteProgramError!void {
    const r: usize = s.rank;
    const job: Job(T) = .{ .s = s, .dst = @ptrCast(dst_bytes.ptr), .src = @ptrCast(src_bytes.ptr) };
    const inner: usize = s.dims[r - 1];
    if (r >= 2 and s.stride[r - 2] == 1 and s.stride[r - 1] != 1 and !s.padded(r - 1) and !s.padded(r - 2)) {
        const rows: usize = s.dims[r - 2];
        const bands = std.math.divCeil(usize, rows, tile) catch unreachable;
        const units = s.elems() / (rows * inner) * bands;
        return exec_utils.parallelRange(BackendError, pool, thread_count, units, 2 * tile * inner * @sizeOf(T), job, Job(T).tiles);
    }
    return exec_utils.parallelRange(BackendError, pool, thread_count, s.elems() / inner, inner * @sizeOf(T), job, Job(T).rows);
}

fn Job(comptime T: type) type {
    return struct {
        s: *const StepView,
        dst: [*]align(1) T,
        src: [*]align(1) const T,

        const Self = @This();

        /// Output rows `lo..hi`.
        fn rows(j: Self, lo: usize, hi: usize, _: usize) BackendError!void {
            const s = j.s;
            const last = s.rank - 1;
            const n: usize = s.dims[last];
            for (lo..hi) |row| {
                const out = j.dst + row * n;
                const off = j.outerOffset(row, last) orelse {
                    @memset(out[0..n], 0);
                    continue;
                };
                const st: usize = s.stride[last];
                const b: usize = s.before[last];
                const e: usize = @min(s.extent[last], n - b);
                // The source run, then any padding around it.
                if (st == 1) @memcpy(out[b..][0..e], j.src[off..][0..e]) else for (0..e) |c| {
                    out[b + c] = j.src[off + c * st];
                }
                if (!s.padded(last)) continue;
                for (0..b) |c| out[c] = j.read(off, last, c);
                for (b + e..n) |c| out[c] = j.read(off, last, c);
            }
        }

        /// Transposes of the two innermost axes: unit `u` is a band of `tile` output
        /// rows in one of the leading positions.
        fn tiles(j: Self, lo: usize, hi: usize, _: usize) BackendError!void {
            const s = j.s;
            const r = s.rank;
            const height: usize = s.dims[r - 2];
            const cols: usize = s.dims[r - 1];
            const sc: usize = s.stride[r - 1];
            const bands = std.math.divCeil(usize, height, tile) catch unreachable;
            for (lo..hi) |u| {
                const lead = u / bands;
                const r0 = (u % bands) * tile;
                const r1 = @min(r0 + tile, height);
                const out = j.dst + lead * height * cols;
                const off = j.outerOffset(lead, r - 2) orelse {
                    @memset(out[r0 * cols .. r1 * cols], 0);
                    continue;
                };
                var c0: usize = 0;
                while (c0 < cols) : (c0 += tile) {
                    const c1 = @min(c0 + tile, cols);
                    for (r0..r1) |i| {
                        for (c0..c1) |c| out[i * cols + c] = j.src[off + i + c * sc];
                    }
                }
            }
        }

        /// The source offset of position `index` over the axes before `axis`, or
        /// null when it lands in zero padding.
        fn outerOffset(j: Self, index: usize, axis: usize) ?usize {
            const s = j.s;
            var rem = index;
            var off: usize = s.base;
            var d = axis;
            while (d > 0) {
                d -= 1;
                const c = rem % s.dims[d];
                rem /= s.dims[d];
                off += (j.coord(d, c) orelse return null) * s.stride[d];
            }
            return off;
        }

        /// The element at output coordinate `c` of axis `d`, from offset `off`.
        fn read(j: Self, off: usize, d: usize, c: usize) T {
            const src_c = j.coord(d, c) orelse return 0;
            return j.src[off + src_c * j.s.stride[d]];
        }

        /// The source coordinate output coordinate `c` of axis `d` reads, or null
        /// for zero padding.
        fn coord(j: Self, d: usize, c: usize) ?usize {
            const s = j.s;
            const e: isize = s.extent[d];
            const at = @as(isize, @intCast(c)) - s.before[d];
            if (at >= 0 and at < e) return @intCast(at);
            if (s.pad == .zero) return null;
            // Mirrored at the edge without repeating it.
            const m = @abs(at);
            return if (m < e) m else @intCast(2 * (e - 1) - @as(isize, @intCast(m)));
        }
    };
}

// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! An append-only list whose elements never move, so other threads may read it
//! while it grows. A store's tensor table and the GPU's buffer table are read by
//! every running program and appended to by whoever holds the context's lock;
//! an `ArrayList` would reallocate under those readers.
//!
//! Elements live in segments that double in size and are never freed before
//! `deinit`. One writer at a time may `append` (the caller serializes writers);
//! any number of readers may index below `count()` at any time.

const std = @import("std");

pub fn StableList(comptime T: type) type {
    return struct {
        segments: [max_segments]?[*]T = @splat(null),
        len: std.atomic.Value(usize) = .init(0),

        const Self = @This();

        /// Segment `k` holds `first << k` elements.
        const first: usize = 64;
        const first_log2: comptime_int = std.math.log2_int(usize, first);
        const max_segments = @bitSizeOf(usize) - first_log2;

        pub const empty: Self = .{};

        /// Elements readers may index: every append made visible so far.
        pub fn count(self: *const Self) usize {
            return self.len.load(.acquire);
        }

        pub fn get(self: *const Self, index: usize) T {
            return self.ptr(index).*;
        }

        pub fn ptr(self: *const Self, index: usize) *T {
            const at = locate(index);
            return &self.segments[at.segment].?[at.offset];
        }

        /// Add `value` and return its index. Writers must not run concurrently.
        pub fn append(self: *Self, allocator: std.mem.Allocator, value: T) error{OutOfMemory}!usize {
            const index = self.len.load(.monotonic);
            const at = locate(index);
            if (self.segments[at.segment] == null) {
                const seg = try allocator.alloc(T, first << @intCast(at.segment));
                self.segments[at.segment] = seg.ptr;
            }
            self.segments[at.segment].?[at.offset] = value;
            // Publish the element (and its segment) before the count that covers it.
            self.len.store(index + 1, .release);
            return index;
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            for (self.segments, 0..) |seg, k| {
                if (seg) |p| allocator.free(p[0 .. first << @intCast(k)]);
            }
            self.* = undefined;
        }

        const Location = struct { segment: usize, offset: usize };

        fn locate(index: usize) Location {
            // Segments before `k` hold `first * (2^k - 1)` elements.
            const q = index / first + 1;
            const k = std.math.log2_int(usize, q);
            return .{ .segment = k, .offset = index - first * ((@as(usize, 1) << k) - 1) };
        }
    };
}

test "stable list keeps element addresses across growth" {
    const a = std.testing.allocator;
    var list: StableList(u32) = .empty;
    defer list.deinit(a);
    const p0 = blk: {
        _ = try list.append(a, 7);
        break :blk list.ptr(0);
    };
    var i: u32 = 1;
    while (i < 5000) : (i += 1) try std.testing.expectEqual(@as(usize, i), try list.append(a, i * 3));
    try std.testing.expectEqual(@as(usize, 5000), list.count());
    try std.testing.expectEqual(p0, list.ptr(0));
    try std.testing.expectEqual(@as(u32, 7), list.get(0));
    i = 1;
    while (i < 5000) : (i += 1) try std.testing.expectEqual(i * 3, list.get(i));
}

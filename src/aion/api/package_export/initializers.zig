// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");

const package_file = @import("../../storage/aion_file.zig");
const types_mod = @import("types.zig");

pub fn exportInitializer(
    allocator: std.mem.Allocator,
    store: *types_mod.StorageManager,
    tid: types_mod.TensorId,
) !package_file.Initializer {
    const tensor = try store.getConst(tid);
    // The writer reads the bytes from the store as it reaches them.
    const data: package_file.TensorData = .{ .source = .{ .len = try tensor.byteLen(), .ctx = store, .id = tid, .read = readTensor } };

    if (tensor.dtype.info().is_quantized) {
        const scheme = try allocator.dupe(u8, if (tensor.dtype == .q4_0) "q4_0" else "q8_0");
        errdefer allocator.free(scheme);
        return .{
            .encoding = .{ .quantized = .{
                .scheme = scheme,
                .logical_dtype = .f32,
                .block_elems = @intCast(tensor.dtype.info().block_elems),
                .block_bytes = @intCast(tensor.dtype.info().block_bytes),
                .quant_axis = @intCast(tensor.quant_axis),
                .params = &.{},
            } },
            .data = data,
        };
    }
    return .{ .encoding = .{ .plain = tensor.dtype }, .data = data };
}

fn readTensor(ctx: *anyopaque, id: u32, offset: usize, out: []u8) package_file.PackageError!void {
    const store: *types_mod.StorageManager = @ptrCast(@alignCast(ctx));
    readWeight(store, id, offset, out) catch |e| return switch (e) {
        error.OutOfMemory => package_file.PackageError.OutOfMemory,
        else => package_file.PackageError.InvalidArgument,
    };
}

/// A model that has run may keep its weights on a device, or only in the order its
/// kernels read. The latter is put back while it is written, one weight at a time.
fn readWeight(store: *types_mod.StorageManager, id: types_mod.TensorId, offset: usize, out: []u8) !void {
    try store.unfoldTensor(id);
    try store.readAtPlacement(id, offset, out);
    if (offset + out.len == try (try store.getConst(id)).byteLen()) store.collectDerived();
}

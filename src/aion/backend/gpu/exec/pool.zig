// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");
const wgpu = @import("../wgpu.zig");
const context = @import("../context.zig");
const Frame = @import("../frame.zig").Frame;
const exe = @import("../../../runtime/executable.zig");
const Error = @import("../../backend.zig").ExecuteProgramError;
const kernels: @import("../pipelines.zig").FloatKernel = .init("pool2d", @embedFile("../kernels/pool.wgsl"));
/// Field order matches `struct Params` in pool.wgsl.
const Params = extern struct {
    src_shape: [4]u32,
    dst_shape: [4]u32,
    kernel: [2]u32,
    stride: [2]u32,
    dilation: [2]u32,
    before: [2]u32,
    after: [2]u32,
    n: u32,
    kind: u32,
};
fn cast(n: usize) Error!u32 {
    return std.math.cast(u32, n) orelse error.Unsupported;
}

pub fn exec(ctx: context.Ctx, frame: *Frame, s: exe.StepPool2D) Error!void {
    const input = try ctx.store.meta(s.x);
    const output = try ctx.store.meta(s.out);
    const shape = s.opts.output(input.shape) catch return error.InvalidArgument;
    if (!std.mem.eql(usize, &shape, output.shape) or input.dtype != output.dtype) return error.ExecutionFailed;
    if (input.chunks != 1 or output.chunks != 1) return error.Unsupported;
    const kernel = switch (input.dtype) {
        .f32 => kernels.f32,
        .f16 => kernels.f16,
        else => return error.Unsupported,
    };
    var n: usize = 1;
    for (output.shape) |d| n *= d;
    if (n == 0) return;

    const src = try ctx.store.acquireConst(s.x);
    defer ctx.store.releaseConst(src.token);
    const dst = try ctx.store.acquireMut(s.out);
    defer ctx.store.releaseMut(dst.token);
    if (!context.storageBindingFits(ctx, src.len) or !context.storageBindingFits(ctx, dst.len)) return error.Unsupported;

    var p: Params = undefined;
    for (0..4) |d| {
        p.src_shape[d] = try cast(input.shape[d]);
        p.dst_shape[d] = try cast(output.shape[d]);
    }
    const o = s.opts;
    p.kernel = .{ try cast(o.kernel_h), try cast(o.kernel_w) };
    p.stride = .{ try cast(o.stride_h), try cast(o.stride_w) };
    p.dilation = .{ try cast(o.dilation_h), try cast(o.dilation_w) };
    p.before = .{ try cast(o.pad_top), try cast(o.pad_left) };
    p.after = .{ try cast(o.pad_bottom), try cast(o.pad_right) };
    p.n = try cast(n);
    p.kind = @backingInt(o.kind);
    const built = try ctx.pipes.get(kernel, "pool");
    const bufs = [_]wgpu.c.WGPUBuffer{ ctx.devmem.bufferFor(src.handle).?, ctx.devmem.bufferFor(dst.handle).? };
    const sizes = [_]u64{ src.len, dst.len };
    try frame.recordCompute(built, &bufs, &sizes, std.mem.asBytes(&p), .{ @max(1, @min(context.ceilDiv(p.n, 64), context.MAX_GROUPS_1D)), 1, 1 });
}

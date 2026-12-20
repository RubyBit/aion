// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
//! Same-shape copies on the GPU: buffer-to-buffer, no kernel.

const context = @import("../context.zig");
const backend_mod = @import("../../backend.zig");
const executable = @import("../../../runtime/executable.zig");

const Ctx = context.Ctx;
const Frame = @import("../frame.zig").Frame;
const ExecuteProgramError = backend_mod.ExecuteProgramError;

/// Chunk-for-chunk device copy (same shape + dtype, compile-validated), recorded
/// as buffer-to-buffer copies in the frame — no kernel, and dtype-agnostic (works
/// for quantized tensors too).
///
/// WebGPU requires copy sizes be 4-byte multiples, and a chunk's LOGICAL length is
/// not always one: an f16 tensor with an odd element count is 2 mod 4. The copy is
/// therefore rounded up to the same 4-byte granularity the allocator already
/// applied (`alignUp` in device_memory.zig). That is safe because each chunk owns
/// its device buffer (these copies pass offset 0), and src and dst have equal
/// `len` and so equal allocations — the extra bytes are padding nothing reads.
pub fn execCopy(ctx: Ctx, frame: *Frame, s: executable.StepCopy) ExecuteProgramError!void {
    const hs = ctx.store;
    const meta = hs.meta(s.dst) catch return error.ExecutionFailed;

    const chunks = meta.chunks;
    var ti: usize = 0;
    while (ti < chunks) : (ti += 1) {
        const src = ctx.store.acquireChunkConst(s.src, ti) catch return error.ExecutionFailed;
        const dst = ctx.store.acquireChunkMut(s.dst, ti) catch return error.ExecutionFailed;
        defer {
            hs.releaseConst(src.token);
            hs.releaseMut(dst.token);
        }
        if (src.len != dst.len) return error.Unsupported;
        const copy_len = (src.len + 3) / 4 * 4;
        frame.recordCopy(
            ctx.devmem.bufferFor(src.handle).?,
            0,
            ctx.devmem.bufferFor(dst.handle).?,
            0,
            copy_len,
        );
    }
}

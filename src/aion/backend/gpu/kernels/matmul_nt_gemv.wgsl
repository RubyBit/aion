// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
// Matvecs against a q8_0 weight (decode, and the few-row products no tile kernel takes):
//   C[z, m, c_off + n] = alpha * sum_k A[z, m, k] * B[z, n, k]  +  beta * C[z, m, c_off + n]
// one workgroup per 32 columns of C (x), row of A (y) and batch (z). B is read once per
// row of A and dequantized in registers. A float B runs matmul_float_gemv.wgsl.
//
// B [N, K] is in `lanes32x16` order (types.QuantBlockOrder): for each group of 32 rows
// and each block, the group's 32 f16 scales (4 vec4), then 2 chunks holding the 32
// rows' 16 quant bytes side by side. One thread owns one row and fetches its 32
// quants with two 16-byte loads; the 32 threads of a chunk read 512 consecutive
// bytes. Segments are 68 vec4s, so every load is aligned.
//
// K is split across slices of the workgroup, whose partials are summed in shared
// memory. More slices for few workgroups keep the GPU occupied: its core count is not
// visible through WebGPU, so `gemv_q8_wide` (16 slices) is picked host-side.

@group(0) @binding(0) var<storage, read>       a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       b: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> cmat: array<f32>;
@group(0) @binding(3) var<uniform>             p: Params;

// Field order matches `Params` in exec/matmul_nt.zig, which says what each is.
struct Params {
    m: u32, n: u32, k: u32, c_row: u32, c_off: u32, alpha: f32, beta: f32,
    a_row: u32, a_batch: u32, a_count: u32, a_repeat: u32, b_batch: u32, b_count: u32, b_repeat: u32,
    _p0: u32, _p1: u32,
};

const W: u32 = 32u; // rows per group, one thread each
const SEG: u32 = 68u; // vec4s per (group, block) segment: 32 * 34 / 16

var<workgroup> partial: array<f32, 512>;

// Sign-extend 4 packed i8s to f32x4.
fn i8x4f(w: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(i32(w << 24u) >> 24u),
        f32(i32(w << 16u) >> 24u),
        f32(i32(w << 8u) >> 24u),
        f32(i32(w) >> 24u),
    );
}

fn gemv(wid: vec3<u32>, lidx: u32, slices: u32) {
    let lane = lidx % W;
    let slice = lidx / W;
    let blocks = p.k / 32u;
    let a_at = (wid.z / p.a_repeat % p.a_count * p.a_batch + wid.y * p.a_row) / 4u;
    let b_at = wid.z / p.b_repeat % p.b_count * p.b_batch + wid.x * blocks * SEG;
    var acc = 0.0;
    for (var kb = slice; kb < blocks; kb += slices) {
        let seg = b_at + kb * SEG;
        let sw = unpack2x16float(b[seg + lane / 8u][(lane / 2u) % 4u]);
        let d = select(sw.x, sw.y, (lane & 1u) == 1u);
        let q0 = b[seg + 4u + lane];
        let q1 = b[seg + 4u + W + lane];
        let av = a_at + kb * 8u;
        let s = dot(i8x4f(q0.x), a[av]) + dot(i8x4f(q0.y), a[av + 1u]) + dot(i8x4f(q0.z), a[av + 2u]) + dot(i8x4f(q0.w), a[av + 3u])
              + dot(i8x4f(q1.x), a[av + 4u]) + dot(i8x4f(q1.y), a[av + 5u]) + dot(i8x4f(q1.z), a[av + 6u]) + dot(i8x4f(q1.w), a[av + 7u]);
        acc += d * s;
    }

    partial[lidx] = acc;
    workgroupBarrier();
    var s = slices / 2u;
    while (s > 0u) {
        if (slice < s) { partial[lidx] = partial[lidx] + partial[lidx + s * W]; }
        workgroupBarrier();
        s = s / 2u;
    }

    let n = wid.x * W + lane;
    if (slice != 0u || n >= p.n) { return; }
    let v = p.alpha * partial[lane];
    let i = (wid.z * p.m + wid.y) * p.c_row + p.c_off + n;
    if (p.beta == 0.0) {
        cmat[i] = v;
    } else {
        cmat[i] = v + p.beta * cmat[i];
    }
}

@compute @workgroup_size(256)
fn gemv_q8(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lidx: u32) {
    gemv(wid, lidx, 8u);
}

// 512 threads, not 1024: Metal caps each pipeline's threadgroup by its register
// use, and naga 29 does not tell the compiler the workgroup size, so a 1024 group
// over that cap is silently skipped (zeros on the paravirtual GPU of the macOS CI
// runners). 512 measured level with 1024 on an M5 (N 64..1536, K 1k..8k). From
// wgpu 30 naga emits [[max_total_threads_per_threadgroup]] (gfx-rs/wgpu#9327),
// so 1024 / 32 slices can return.
@compute @workgroup_size(512)
fn gemv_q8_wide(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lidx: u32) {
    gemv(wid, lidx, 16u);
}

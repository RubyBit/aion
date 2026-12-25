// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
// Dequantize a q8_0 B [batches, N, K] in `lanes32x16` order into an f32 [batches, K, N]
// scratch buffer, for the f32 GEMM to read. One extra bandwidth pass over B, cheap
// next to the GEMM it unblocks; the frame's pass ordering serializes scratch reuse
// across chunks. Grid-stride dispatch (see pointwise.wgsl).

@group(0) @binding(0) var<storage, read>       src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform>             p: Params;

// k: whole blocks of it. count: blocks over every batch, zero rows included.
struct Params { n: u32, k: u32, count: u32, _p0: u32 };

fn i8x4f(w: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(i32(w << 24u) >> 24u),
        f32(i32(w << 16u) >> 24u),
        f32(i32(w << 8u) >> 24u),
        f32(i32(w) >> 24u),
    );
}

/// Four elements of column `n`, from row `k`.
fn put(k: u32, n: u32, q: vec4<f32>) {
    dst[k * p.n + n] = q.x;
    dst[(k + 1u) * p.n + n] = q.y;
    dst[(k + 2u) * p.n + n] = q.z;
    dst[(k + 3u) * p.n + n] = q.w;
}

// One work item = one (row, block) (see matmul_nt_gemv.wgsl on the order):
// dequantize its 32 elements into the transposed scratch. The 32 items sharing a
// (group, block) read one segment: quant word `j` of row `lane` is word `j % 4`
// of that row's 16-byte slot in chunk `j / 4`.
@compute @workgroup_size(64)
fn q8_to_f32(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let step = nwg.x * 64u;
    let blocks = p.k / 32u;
    for (var i = g.x; i < p.count; i += step) {
        let lane = i % 32u;
        let kb = (i / 32u) % blocks;
        let grp = i / (32u * blocks); // counted through the batches
        let groups = (p.n + 31u) / 32u;
        let n = grp % groups * 32u + lane;
        if (n >= p.n) { continue; } // a zero row filling up the last group
        let seg = (grp * blocks + kb) * 272u;
        let sw = unpack2x16float(src[seg + lane / 2u]);
        let d = select(sw.x, sw.y, (lane & 1u) == 1u);
        for (var j = 0u; j < 8u; j += 1u) {
            let q = i8x4f(src[seg + 16u + ((j / 4u) * 32u + lane) * 4u + j % 4u]) * d;
            put(grp / groups * p.k + kb * 32u + j * 4u, n, q);
        }
    }
}

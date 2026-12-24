// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
// Matvec over a float B, one row of A at a time:
//   C[c_off + n] = alpha * sum_k A[a_off * 4 + k] * B[k, n]  +  beta * C[c_off + n]
// with B stored [K, N] (`gemv_columns`) or as its rows, [N, K] (`gemv_rows`).
//
// `Elem` is the operands' type in memory, f32 or f16 (`pipelines.FloatKernel`); the
// sums are f32 either way. B is read exactly once, as vec4s: K % 4 == 0, and for
// `gemv_columns` N % 4 == 0 too.

@group(0) @binding(0) var<storage, read>       a: array<vec4<Elem>>;
@group(0) @binding(1) var<storage, read>       b: array<vec4<Elem>>;
@group(0) @binding(2) var<storage, read_write> cmat: array<Elem>;
@group(0) @binding(3) var<uniform>             p: Params;

// Field order matches `GemvParams` in exec/matmul.zig.
struct Params { k: u32, n: u32, a_off: u32, c_off: u32, alpha: f32, beta: f32, _p0: u32, _p1: u32 };

fn store(n: u32, total: f32) {
    let v = p.alpha * total;
    let i = p.c_off + n;
    if (p.beta == 0.0) {
        cmat[i] = Elem(v);
    } else {
        cmat[i] = Elem(v + p.beta * f32(cmat[i]));
    }
}

// A thread owns 4 adjacent columns and reads them as one vec4 per K row, so a warp
// streams 32 consecutive vec4s of each row; K is split over `LANES` threads per
// column quad, which gives the launch its occupancy (see `gemv_q8_kmajor` in
// matmul_gemv.wgsl).
const LANES: u32 = 32u;
const QUADS: u32 = 32u; // column quads per workgroup

var<workgroup> quad_sums: array<vec4<f32>, 1024>;

@compute @workgroup_size(1024)
fn gemv_columns(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lidx: u32) {
    let quad_local = lidx % QUADS;
    let klane = lidx / QUADS;
    let quad = wid.x * QUADS + quad_local;
    let quads = p.n / 4u;
    let in_bounds = quad < quads;

    var acc = vec4<f32>(0.0);
    if (in_bounds) {
        for (var k = klane; k < p.k; k += LANES) {
            acc += f32(a[p.a_off + k / 4u][k % 4u]) * vec4<f32>(b[k * quads + quad]);
        }
    }

    quad_sums[lidx] = acc;
    workgroupBarrier();
    var s = LANES / 2u;
    while (s > 0u) {
        if (klane < s) { quad_sums[lidx] += quad_sums[lidx + s * QUADS]; }
        workgroupBarrier();
        s = s / 2u;
    }

    if (in_bounds && klane == 0u) {
        for (var j = 0u; j < 4u; j += 1u) { store(quad * 4u + j, quad_sums[quad_local][j]); }
    }
}

// 8 output rows x 32 lanes: a row's lanes stride its vec4s, then add up.
const TPR: u32 = 32u; // lanes per output row
const RPW: u32 = 8u;  // output rows per workgroup

var<workgroup> row_sums: array<f32, 256>;

@compute @workgroup_size(256)
fn gemv_rows(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lidx: u32) {
    let lane = lidx % TPR;
    let n = wid.x * RPW + lidx / TPR;
    let in_bounds = n < p.n;

    var acc = 0.0;
    if (in_bounds) {
        let chunks = p.k / 4u;
        for (var i = lane; i < chunks; i += TPR) {
            acc += dot(vec4<f32>(b[n * chunks + i]), vec4<f32>(a[p.a_off + i]));
        }
    }

    row_sums[lidx] = acc;
    workgroupBarrier();
    var s = TPR / 2u;
    while (s > 0u) {
        if (lane < s) { row_sums[lidx] += row_sums[lidx + s]; }
        workgroupBarrier();
        s = s / 2u;
    }

    if (in_bounds && lane == 0u) { store(n, row_sums[lidx]); }
}

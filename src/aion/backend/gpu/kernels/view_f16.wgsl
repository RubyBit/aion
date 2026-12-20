// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
// The f16 twin of view.wgsl's concat copy, at ELEMENT granularity, taken when
// adjacent inputs meet inside one u32 word. `shader-f16` gives 2-byte
// storage addressing, so an invocation owns one element and neighbours never share
// a destination word: no lane masking, no atomics, no tail handling.

enable f16;

@group(0) @binding(0) var<storage, read>       x: array<f16>;
@group(0) @binding(1) var<storage, read_write> o: array<f16>;
@group(0) @binding(2) var<uniform>             p: Params;

/// Same layout as view.wgsl's Params, but every field counts ELEMENTS.
struct Params {
    total: u32,
    rank: u32,
    base: u32,
    src_base: u32,
    dshape: array<vec4<u32>, 2>,
    sstride: array<vec4<u32>, 2>,
};

const WG: u32 = 64u;

// Contiguous-run copy for ConcatScalar: run r of `run_len` elements lands at
// o[base + r * run_stride]. Adjacent concat inputs may end and begin inside one
// u32 word; addressing elements means neither dispatch can disturb the other.
@compute @workgroup_size(64)
fn strided_copy_f16(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let stride = nwg.x * WG;
    let run_len = p.dshape[0].x;
    let run_stride = p.sstride[0].x;
    for (var idx = gid.x; idx < p.total; idx += stride) {
        o[p.base + (idx / run_len) * run_stride + (idx % run_len)] = x[p.src_base + idx];
    }
}

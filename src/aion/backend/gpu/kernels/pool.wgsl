// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
// Pool2D over packed NHWC: one work item per output element, folded in f32. `Elem`
// is the tensors' type in memory, f32 or f16 (`pipelines.FloatKernel`).
struct Params {
    src_shape: vec4<u32>,
    dst_shape: vec4<u32>,
    // Height, then width.
    kernel: vec2<u32>,
    stride: vec2<u32>,
    dilation: vec2<u32>,
    before: vec2<u32>,
    after: vec2<u32>,
    n: u32,    // output elements
    kind: u32, // `window.PoolKind`
};
const MAX: u32 = 0u;
const AVG: u32 = 1u;

@group(0) @binding(0) var<storage, read> x: array<Elem>;
@group(0) @binding(1) var<storage, read_write> y: array<Elem>;
@group(0) @binding(2) var<uniform> p: Params;

/// Output element `i`'s (n, h, w, c) coordinate.
fn outCoord(i: u32) -> vec4<u32> {
    var rem = i;
    var coord: vec4<u32>;
    for (var d = 3; d >= 0; d--) { coord[d] = rem % p.dst_shape[d]; rem /= p.dst_shape[d]; }
    return coord;
}

/// `window.Taps.tapsBefore`, height and width at once.
fn tapsBefore(start: vec2<u32>, limit: vec2<u32>) -> vec2<u32> {
    let room = max(limit, start) - start;
    return min(p.kernel, (room + p.dilation - 1u) / p.dilation);
}

@compute @workgroup_size(64)
fn pool(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
    let size = p.src_shape.yz;
    for (var i = gid.x; i < p.n; i += ng.x * 64u) {
        let coord = outCoord(i);
        // As `window.Taps.at`: positions count from the start of the padding.
        let start = coord.yz * p.stride;
        let skipped = tapsBefore(start, p.before);
        let end = tapsBefore(start, p.before + size);
        var acc = select(0.0, bitcast<f32>(0xff800000u), p.kind == MAX);
        for (var kh = skipped.x; kh < end.x; kh++) {
            for (var kw = skipped.y; kw < end.y; kw++) {
                let at = start + vec2(kh, kw) * p.dilation - p.before;
                let v = f32(x[((coord.x * size.x + at.x) * size.y + at.y) * p.src_shape.w + coord.w]);
                if (p.kind != MAX) {
                    acc += v;
                } else if ((bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u || v > acc) {
                    acc = v; // a NaN wins, as on the CPU
                }
            }
        }
        if (p.kind != MAX) {
            let inside = end - skipped;
            let padded = tapsBefore(start, p.before + size + p.after);
            let count = select(inside.x * inside.y, padded.x * padded.y, p.kind == AVG);
            acc /= f32(max(count, 1u));
        }
        y[i] = Elem(acc);
    }
}

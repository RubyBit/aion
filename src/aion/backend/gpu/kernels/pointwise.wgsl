// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
// The math of the elementwise ops that is more than a builtin, shared by every
// kernel `exec/map.zig` generates. These replicate the CPU's fast approximations
// (cpu/kernels/fast_math.zig) operation for operation, so an activation agrees
// with the CPU to the last bit rather than to a tolerance: the gap between exact
// and approximate is tiny per element but biases downstream argmax and greedy decode.

fn expApprox(x_in: f32) -> f32 {
    let x_c = clamp(x_in, -80.0, 80.0);
    let y = x_c * 1.4426950408889634;
    let n = i32(floor(y + 0.5));
    let t = (y - f32(n)) * 0.6931471805599453;
    let e2 = bitcast<f32>(u32(n + 127) << 23u);
    return e2 * (1.0 + t * (1.0 + t * (0.5 + t * (0.16666667 + t * 0.041666668))));
}

fn sigmoidApprox(v: f32) -> f32 {
    var y: f32;
    if (v >= 0.0) { y = 1.0 / (1.0 + expApprox(-v)); } else { let e = expApprox(v); y = e / (1.0 + e); }
    return clamp(y, 0.0, 1.0);
}

fn tanhApprox(v: f32) -> f32 { return clamp(2.0 * sigmoidApprox(2.0 * v) - 1.0, -1.0, 1.0); }

// The tanh form of gelu.
fn geluApprox(v: f32) -> f32 {
    let inner = 0.7978845608028654 * (v + 0.044715 * (v * v * v));
    return 0.5 * v * (1.0 + tanhApprox(inner));
}

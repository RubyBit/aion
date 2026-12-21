// Helpers every attention kernel shares, appended to each one's source. A kernel
// binds `pos` (i32), `rel` and `bias` (f32), and its `Params` carry the fields
// these read.

// Keys a query may attend to, as `[lo, hi)`. Mirrors `graph.AttentionWindow.keys`;
// passed as three u32 rather than a struct to avoid uniform-struct alignment rules.
fn window_keys(left: u32, right: u32, chunk: u32, query_pos: u32, kv_end: u32) -> vec2<u32> {
    var anchor = query_pos;
    var span = 1u;
    if (chunk > 0u) {
        anchor = (query_pos / chunk) * chunk;
        span = chunk;
    }
    var hi = kv_end;
    if (right < kv_end) { hi = min(kv_end, anchor + span + right); }
    return vec2<u32>(anchor - min(anchor, left), hi);
}

// Where query `l` of batch `b` sits: its given position, else among the last `tl`
// of the `t_cap` keys -- the row itself when there are as many queries as keys.
fn queryPosition(b: u32, l: u32) -> u32 {
    if (p.has_pos != 0u) { return u32(pos[b * p.tl + l]); }
    return p.t_cap - p.tl + l;
}

// Gemma-style logit soft cap, `cap * tanh(x / cap)`; a cap of 0 leaves `x` alone.
// Accurate, not approximated: the cap multiplies any error in the tanh (50 in
// Gemma's audio tower), so it is built on the builtin `exp`, with |x / cap| held
// to 9, beyond which tanh rounds to 1. The CPU's `fast_math.tanhVecF32` matches.
fn softCap(x: f32, cap: f32) -> f32 {
    if (cap <= 0.0) { return x; }
    let e = exp(-2.0 * min(abs(x / cap), 9.0));
    return sign(x) * cap * (1.0 - e) / (1.0 + e);
}

// The score of query row (b, h, l), at `q_pos`, against logical key `key`, from
// their dot product: `(dot + rel[b, h, l, rel_zero + key - q_pos]) * scale`, soft
// capped, plus `bias[b, h, l, key]` -- the graph's `Attention` and the CPU's. A
// `rel` offset outside `[0, rel_p)` adds nothing; `bias` broadcasts over a batch
// or head axis whose stride is 0.
fn score(dot: f32, b: u32, h: u32, l: u32, q_pos: u32, key: u32) -> f32 {
    var x = dot;
    if (p.has_rel != 0u) {
        let at = i32(p.rel_zero + key) - i32(q_pos);
        if (at >= 0 && u32(at) < p.rel_p) { x += rel[((b * p.th + h) * p.tl + l) * p.rel_p + u32(at)]; }
    }
    x = softCap(x * p.scale, p.soft_cap);
    if (p.has_bias != 0u) { x += bias[b * p.bias_b + h * p.bias_h + l * p.t_cap + key]; }
    return x;
}

// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

use crate::Error;
use crate::graph::Value;

/// `x * k`, by a shared one-element constant: the cost does not grow with `x`.
pub fn scale(x: Value<'_>, k: f32) -> Value<'_> {
    if k == 1.0 { x } else { x * k }
}

/// `x + k`, by a shared one-element constant.
pub fn shift(x: Value<'_>, k: f32) -> Value<'_> {
    if k == 0.0 { x } else { x + k }
}

/// `cap * tanh(x / cap)`, a smooth clamp to `(-cap, cap)`, as Gemma applies to
/// attention and final logits. A `cap` of 0 or less leaves `x` alone, as the
/// attention op reads its own soft cap.
pub fn softcap(x: Value<'_>, cap: f32) -> Value<'_> {
    if cap.is_nan() || cap <= 0.0 {
        return x;
    }
    if !cap.is_finite() {
        x.builder().fail(Error::invalid("nn::softcap", "the cap must be finite"));
        return x.builder().dead();
    }
    scale(scale(x, 1.0 / cap).tanh(), cap)
}

// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//! Stateless helpers whose number goes in as a one-element constant: the core has
//! no scalar operand.
const std = @import("std");
const layer = @import("layer.zig");

const Builder = layer.Builder;
const TensorRef = layer.TensorRef;
const Error = layer.Error;

/// `x * k`. The constant is one element whatever `x`'s size, and shared by every
/// use of the same `k`.
pub fn scale(bld: *Builder, x: TensorRef, k: f32) Error!TensorRef {
    if (k == 1.0) return x;
    return bld.mul(x, try bld.constant(k));
}

/// `x + k`, as `scale`.
pub fn shift(bld: *Builder, x: TensorRef, k: f32) Error!TensorRef {
    if (k == 0.0) return x;
    return bld.add(x, try bld.constant(k));
}

/// `cap * tanh(x / cap)`, a smooth clamp to `(-cap, cap)`; `cap <= 0` returns `x`,
/// as the attention op reads its own soft cap.
pub fn softcap(bld: *Builder, x: TensorRef, cap: f32) Error!TensorRef {
    if (!(cap > 0.0)) return x;
    if (!std.math.isFinite(cap)) return Error.InvalidArgument;
    return scale(bld, try bld.unary(.tanh, try scale(bld, x, 1.0 / cap)), cap);
}

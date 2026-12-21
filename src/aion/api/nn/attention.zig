// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");

const types = @import("../../backend/types.zig");
const package_export = @import("../package_export.zig");
const layer = @import("layer.zig");
const linear = @import("linear.zig");

const Builder = layer.Builder;
const TensorRef = layer.TensorRef;
const Tensor = layer.Tensor;
const Dim = layer.Dim;
const DType = layer.DType;
const Error = layer.Error;
const Linear = linear.Linear;

pub const OutputAlias = package_export.OutputAlias;
pub const InputRoleDecl = package_export.InputRoleDecl;

/// Rotary position embedding over `x: [batch, seq, heads, head_dim]`, driven by i32
/// `positions: [batch, seq]`. It holds no weights, so it adds no scope.
pub const RoPE = struct {
    /// Rotation base (`theta`).
    base_frequency: f32 = 10000.0,
    /// Linear position scaling for context extension (1.0 = none).
    scale_factor: f32 = 1.0,
    /// Fraction of each head's pairs to rotate (1.0 = all of them).
    rope_proportion: f32 = 1.0,

    pub fn forward(self: RoPE, bld: *Builder, x: TensorRef, positions: TensorRef) Error!TensorRef {
        return bld.rope1d(x, positions, self.base_frequency, self.scale_factor, self.rope_proportion);
    }
};

/// Independent 1-D RoPE per spatial axis, over consecutive head-dim slices: a 2-D
/// patch rotates its first half by its x position and its second half by its y.
pub const AxialRoPE = struct {
    base_frequency: f32 = 10000.0,

    pub fn forward(self: AxialRoPE, bld: *Builder, x: TensorRef, positions: []const TensorRef) Error!TensorRef {
        if (positions.len == 0 or positions.len > 4) return Error.InvalidArgument;
        const shape = try layer.shapeOf(bld, x);
        const head_dim = shape[shape.len - 1];
        if (head_dim % positions.len != 0) return Error.InvalidArgument;
        const width = head_dim / positions.len;
        var parts: [4]TensorRef = undefined;
        for (positions, 0..) |pos, i| {
            parts[i] = try bld.rope1d(try layer.sliceLast(bld, x, i * width, width), pos, self.base_frequency, 1.0, 1.0);
        }
        return bld.concat(parts[0..positions.len], -1);
    }
};

/// A `[batch, capacity, kv_heads, head_dim]` key/value cache that the runtime
/// allocates, zero-fills, and carries across runs.
///
/// This bundles the three things a cache needs, which every converter wires by
/// hand and which are easy to get subtly wrong:
///  1. the cache *input* (a public input the runtime owns),
///  2. the `sequenceAppend` that writes this step's K/V at `write_index`,
///  3. the role declaration + output alias that make it persistent.
///
/// Roles and aliases are consumed by `compile`/`export`, not by the `Builder`, so
/// `roleDecl()` and `alias()` hand them back for the caller to pass along. That is
/// the API shape; hiding it would mean hiding `compile`'s options.
pub const KVCache = struct {
    input: TensorRef,
    current: TensorRef,
    /// Element type of the cache store. f16 halves cache footprint and is what the
    /// cached-attention op expects for large contexts.
    dtype: types.DType,
    axis: u8,
    capacity_symbol: ?[]const u8,
    growable: bool,
    retained_history_tokens: u32,

    const Self = @This();

    pub const Options = struct {
        /// Name for the cache input, so it is addressable from the loaded model.
        name: ?[]const u8 = null,
        dtype: types.DType = .f16,
        /// Fixed capacity along the time axis. Ignored when `capacity_symbol` is set.
        capacity: usize = 0,
        /// Free (symbolic) capacity axis; the loader sizes it. Must also be declared
        /// on the builder via `symbolicDim`, which `bind` does for you.
        capacity_symbol: ?[]const u8 = null,
        /// Let the runtime grow the cache on demand up to its bound.
        growable: bool = false,
        /// Bound semantic cache history without constraining append width.
        retained_history_tokens: u32 = 0,
    };

    /// Declare the cache input, `[batch, capacity, kv_heads, head_dim]`.
    pub fn init(
        bld: *Builder,
        batch: usize,
        kv_heads: usize,
        head_dim: usize,
        opts: Options,
    ) Builder.Error!Self {
        if (batch == 0 or kv_heads == 0 or head_dim == 0) return Builder.Error.InvalidArgument;

        // A symbolic axis still needs a concrete authoring placeholder for eager
        // shape inference; 1 is enough and the loader overrides it.
        const capacity: usize = if (opts.capacity_symbol != null)
            @max(@as(usize, 1), opts.capacity)
        else if (opts.capacity == 0)
            return Builder.Error.InvalidArgument
        else
            opts.capacity;

        const shape = [_]usize{ batch, capacity, kv_heads, head_dim };
        const input: TensorRef = try bld.input(opts.dtype, &shape);
        if (opts.name) |n| _ = try bld.name(input, n);
        if (opts.capacity_symbol) |sym| try bld.symbolicDim(input, 1, sym);

        return .{
            .input = input,
            .current = input,
            .dtype = opts.dtype,
            .axis = 1,
            .capacity_symbol = opts.capacity_symbol,
            .growable = opts.growable,
            .retained_history_tokens = opts.retained_history_tokens,
        };
    }

    /// Append this step's K or V, casting to the cache dtype.
    ///
    /// `kv` is `[batch, seq, kv_heads, head_dim]` — what `Attention.project`
    /// returns and the cache stores. Keeping the projection and cache layouts the
    /// same makes multi-KV-head append a direct operation.
    pub fn append(self: *Self, bld: *Builder, kv: TensorRef, write_index: TensorRef) Builder.Error!TensorRef {
        const dims: []const usize = bld.knownShape(kv) orelse return Builder.Error.InvalidArgument;
        const store: []const usize = bld.knownShape(self.input) orelse return Builder.Error.InvalidArgument;
        if (dims.len != 4 or store.len != 4) return Builder.Error.InvalidArgument;

        const kv_heads: usize = store[2];
        if (dims[2] != kv_heads or dims[3] != store[3]) return Builder.Error.ShapeMismatch;

        const cast_kv: TensorRef = if (bld.dtypeOf(kv)) |dt|
            (if (dt == self.dtype) kv else try bld.cast(kv, self.dtype))
        else
            try bld.cast(kv, self.dtype);

        self.current = try bld.sequenceAppend(self.current, cast_kv, write_index);
        return self.current;
    }

    /// Hand to `compile`/`export` so the runtime allocates and zero-fills the cache.
    pub fn roleDecl(self: Self) InputRoleDecl {
        return .{
            .input = self.input,
            .kind = .sequence_cache,
            .axis = self.axis,
            .capacity_symbol = self.capacity_symbol,
            .zero_init = true,
            .allow_growable = self.growable,
            .retained_history_tokens = self.retained_history_tokens,
        };
    }

    /// The updated cache after the last `append`.
    ///
    /// This must be listed among `compile`/`export` outputs: an output alias is
    /// resolved by *output index*, so a cache that is not an output has nothing to
    /// alias to and `compile` rejects it.
    pub fn outputRef(self: Self) TensorRef {
        return self.current;
    }

    /// Hand to `compile`/`export` so the updated cache is written back over the
    /// input, making it persist across runs. Pair with `outputRef()` in the output
    /// list.
    pub fn alias(self: Self) OutputAlias {
        return .{ .input = self.input, .output = self.current };
    }
};

/// Grouped-query attention, over a KV cache (decode) or a plain sequence (prefill,
/// encoders). Q, K and V are separate projections, the way checkpoints ship them;
/// `kv_heads < heads` is grouped-query attention, `heads % kv_heads == 0`.
///
/// `k_proj` and `v_proj` go together: without them the layer writes no cache and
/// attends over one another layer wrote (Gemma 4 shares one across a run of layers),
/// and `project` gives no K or V.
pub const Attention = struct {
    q_proj: Linear,
    k_proj: ?Linear = null,
    v_proj: ?Linear = null,
    o_proj: Linear,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    /// Logit scale: `1 / sqrt(head_dim)` for textbook attention.
    scale: f32,
    window: Builder.AttentionWindow = .causal,
    /// `cap * tanh(logits / cap)` on the attention logits (0 = off).
    attn_logits_soft_cap: f32 = 0.0,
    name: ?[]const u8 = null,

    /// Q, K and V in attention layout, `[batch, seq, heads, head_dim]` (K and V with
    /// `kv_heads`): the layout norms, RoPE, the cache and attention all read.
    pub const Projected = struct {
        q: TensorRef,
        k: ?TensorRef,
        v: ?TensorRef,
    };

    fn check(self: Attention) Error!void {
        if (self.heads == 0 or self.kv_heads == 0 or self.head_dim == 0) return Error.InvalidArgument;
        if (self.heads % self.kv_heads != 0) return Error.InvalidArgument;
        if ((self.k_proj == null) != (self.v_proj == null)) return Error.InvalidArgument;
        if (!std.math.isFinite(self.scale)) return Error.InvalidArgument;
    }

    /// Project and split into heads, without touching a cache: Q/K norms and RoPE
    /// go between this and `attend`.
    pub fn project(self: Attention, bld: *Builder, x: TensorRef) Error!Projected {
        try self.check();
        const scope = try layer.enter(bld, self.name);
        defer layer.leave(bld, scope);
        const q = try layer.at(self.q_proj, "q_proj").forward(bld, x);
        const k = if (self.k_proj) |p| try layer.at(p, "k_proj").forward(bld, x) else null;
        const v = if (self.v_proj) |p| try layer.at(p, "v_proj").forward(bld, x) else null;

        // Batch and sequence carry over as authored, so a free axis stays free.
        const dims = try layer.Dims.of(bld, q);
        if (dims.len < 2) return Error.InvalidArgument;
        const batch = dims.buf[0];
        const seq: Dim = if (dims.len >= 3) dims.buf[1] else .{ .size = 1 };
        const kv_shape = [_]Dim{ batch, seq, .{ .size = self.kv_heads }, .{ .size = self.head_dim } };
        return .{
            .q = try layer.reshape(bld, q, &.{ batch, seq, .{ .size = self.heads }, .{ .size = self.head_dim } }),
            .k = if (k) |t| try layer.reshape(bld, t, &kv_shape) else null,
            .v = if (v) |t| try layer.reshape(bld, t, &kv_shape) else null,
        };
    }

    /// Attend `q` over `k` and `v` (`[batch, t, kv_heads, head_dim]`), then project
    /// out. `query_positions` defaults to each query's row and `kv_lengths` to `t`,
    /// so causal attention with unequal query and key lengths needs the positions.
    pub fn attend(
        self: Attention,
        bld: *Builder,
        q: TensorRef,
        k: TensorRef,
        v: TensorRef,
        query_positions: ?TensorRef,
        kv_lengths: ?TensorRef,
    ) Error!TensorRef {
        try self.check();
        const scope = try layer.enter(bld, self.name);
        defer layer.leave(bld, scope);
        const out = try bld.attention(q, k, v, .{ .query_positions = query_positions, .kv_lengths = kv_lengths }, self.scale, self.window, self.attn_logits_soft_cap);
        // Heads merge back into one feature axis; batch and time carry over.
        const dims = try layer.Dims.of(bld, out);
        const shape = try layer.shapeOf(bld, out);
        if (dims.len != 4) return Error.InvalidArgument;
        const flat = try layer.reshape(bld, out, &.{ dims.buf[0], dims.buf[1], .{ .size = shape[2] * shape[3] } });
        return layer.at(self.o_proj, "o_proj").forward(bld, flat);
    }
};

/// Relative-position multi-head self-attention (Transformer-XL, Conformer).
///
/// A score is `((q + u)·k_j + (q + v)·pos[zero + j - i]) * scale`: the content term
/// is ordinary attention of `q + u`, the position term one matmul against the table,
/// which attention adds as its `rel` input.
///
/// `pos_emb` is the projected table laid out as that matmul reads it,
/// `[heads, head_dim, P]`, and `pos_bias_u`, `pos_bias_v` the `[heads, head_dim]`
/// learned biases, or null for a model without them; `heads` and `head_dim` are
/// read off `pos_emb`, so nothing can disagree with it. A `mask` `[query, key]`,
/// for what a window cannot say (streaming padding), is a graph value, so it is
/// passed per call: a layer holds weights and settings only.
pub const RelPosSelfAttention = struct {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    pos_emb: Tensor,
    pos_bias_u: ?Tensor = null,
    pos_bias_v: ?Tensor = null,
    /// Logit scale, usually `1 / sqrt(head_dim)`.
    scale: f32,
    window: Builder.AttentionWindow = .full,
    /// Null is the middle row, for a symmetric table.
    relative_zero_index: ?usize = null,
    attn_logits_soft_cap: f32 = 0.0,
    name: ?[]const u8 = null,

    pub const Projected = struct { q: TensorRef, k: TensorRef, v: TensorRef };

    fn heads(self: RelPosSelfAttention) Error![2]usize {
        const pe = self.pos_emb.shape;
        if (pe.len != 3 or pe[0] == 0 or pe[1] == 0 or pe[2] == 0) return Error.InvalidArgument;
        return .{ pe[0], pe[1] };
    }

    /// Q, K and V split into heads, `[batch, time, heads, head_dim]` each; a streaming
    /// encoder puts cached K and V in front between this and `attend`.
    pub fn project(self: RelPosSelfAttention, bld: *Builder, x: TensorRef) Error!Projected {
        const h, const d = try self.heads();
        const scope = try layer.enter(bld, self.name);
        defer layer.leave(bld, scope);
        const xd = try layer.Dims.of(bld, x);
        if (xd.len < 2) return Error.InvalidArgument;
        const head_shape = [_]Dim{ xd.buf[0], xd.buf[1], .{ .size = h }, .{ .size = d } };
        return .{
            .q = try layer.reshape(bld, try layer.at(self.q_proj, "q_proj").forward(bld, x), &head_shape),
            .k = try layer.reshape(bld, try layer.at(self.k_proj, "k_proj").forward(bld, x), &head_shape),
            .v = try layer.reshape(bld, try layer.at(self.v_proj, "v_proj").forward(bld, x), &head_shape),
        };
    }

    /// Attend and project out. `k` and `v` may be longer than `q` along time: that
    /// is attending over cached history.
    pub fn attend(self: RelPosSelfAttention, bld: *Builder, q: TensorRef, k: TensorRef, v: TensorRef, mask: ?TensorRef) Error!TensorRef {
        const h, const d = try self.heads();
        if (!std.math.isFinite(self.scale) or !std.math.isFinite(self.attn_logits_soft_cap)) return Error.InvalidArgument;
        const scope = try layer.enter(bld, self.name);
        defer layer.leave(bld, scope);
        const q_u = if (self.pos_bias_u) |u| try bld.add(q, try layer.weight(bld, u, "pos_bias_u", null)) else q;
        const q_v = if (self.pos_bias_v) |v_bias| try bld.add(q, try layer.weight(bld, v_bias, "pos_bias_v", null)) else q;
        // [batch, heads, query, P]: every query against every relative offset.
        const rel = try bld.matmul(try bld.permute(q_v, &.{ 0, 2, 1, 3 }), try layer.weight(bld, self.pos_emb, "pos_emb", null), 1.0);
        const bias: ?TensorRef = if (mask) |m| blk: {
            const md = try layer.Dims.of(bld, m);
            if (md.len != 2) return Error.InvalidArgument;
            break :blk try layer.reshape(bld, m, &.{ .{ .size = 1 }, .{ .size = 1 }, md.buf[0], md.buf[1] });
        } else null;
        const out = try bld.attention(q_u, k, v, .{
            .rel = rel,
            .rel_zero_index = self.relative_zero_index orelse (self.pos_emb.shape[2] / 2),
            .bias = bias,
        }, self.scale, self.window, self.attn_logits_soft_cap);
        const od = try layer.Dims.of(bld, out);
        if (od.len < 2) return Error.InvalidArgument;
        const flat = try layer.reshape(bld, out, &.{ od.buf[0], od.buf[1], .{ .size = h * d } });
        return layer.at(self.o_proj, "o_proj").forward(bld, flat);
    }

    /// `x` is `[batch, time, heads * head_dim]`; so is the result.
    pub fn forward(self: RelPosSelfAttention, bld: *Builder, x: TensorRef, mask: ?TensorRef) Error!TensorRef {
        const p = try self.project(bld, x);
        return self.attend(bld, p.q, p.k, p.v, mask);
    }
};

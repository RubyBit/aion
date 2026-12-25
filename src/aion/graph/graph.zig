// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");

const types = @import("../backend/types.zig");
const dim_mod = @import("dim.zig");

pub const DType = types.DType;
pub const ElemwiseBinaryOp = types.ElemwiseBinaryOp;
pub const UnaryOp = types.UnaryOp;
pub const ReduceOp = types.ReduceOp;
pub const PadMode = types.PadMode;
pub const Dim = dim_mod.Dim;
pub const Shape = dim_mod.Shape;
const MAX_CONCAT_INPUTS: usize = 16;

pub const ValueId = u32;
pub const NodeId = u32;
pub const RegionId = u32;

/// External binding id (typically a `storage.manager.TensorId`).
///
/// This is kept as a plain integer to avoid importing storage modules here.
pub const ExternalId = u32;

pub const Value = struct {
    /// If null, inference will fill this in.
    dtype: ?DType = null,
    /// Shape owned by the graph arena. Empty => unknown.
    shape: []const usize = &[_]usize{},

    /// The formula of each axis of `shape` that is free, null for a fixed one. Empty
    /// when all are fixed, as in every graph built to run. Read an axis with `dim`.
    formulas: []const ?u32 = &.{},

    /// Producing node if any.
    producer: ?NodeId = null,

    /// The author's name for this value, arena-owned like `shape`. It lives here
    /// rather than on the Builder because the graph is the only thing alive in
    /// all three phases a diagnostic can fire in, and the strings were always
    /// allocated in this arena anyway.
    name: ?[]const u8 = null,

    /// Optional binding to an externally managed tensor.
    external: ?ExternalId = null,

    /// True when `external` is a weight rather than a buffer the caller rewrites
    /// between runs, so a pass may derive a repacked copy of it. False by default:
    /// a binder that omits it pays for a copy, it does not read stale bytes.
    external_is_param: bool = false,

    pub fn dim(self: Value, axis: usize) Dim {
        return .{ .size = self.shape[axis], .formula = if (self.formulas.len == 0) null else self.formulas[axis] };
    }

    pub fn dims(self: Value) Shape {
        var out: Shape = .{ .rank = self.shape.len };
        for (out.axes[0..out.rank], 0..) |*d, i| d.* = self.dim(i);
        return out;
    }
};

/// Op ids shared by graph ops and serialized package node ops, without gaps.
/// `Op.Attention`'s optional inputs, as graph values or builder handles.
pub fn AttentionInputs(comptime V: type) type {
    return struct {
        query_positions: ?V = null,
        kv_lengths: ?V = null,
        /// `[B, H_q, L_q, P]`, read at `rel_zero_index + key - query position`.
        rel: ?V = null,
        rel_zero_index: usize = 0,
        /// `[1|B, 1|H_q, L_q, T]`, added after the softcap.
        bias: ?V = null,
    };
}

pub const OpTag = enum(u16) {
    MatMul = 0,
    ElemwiseBinary = 1,
    Unary = 2,
    Softmax = 3,
    Conv1D = 4,
    Conv2D = 5,
    LayerNorm = 6,
    RMSNorm = 7,
    Reduce = 8,
    Concat = 9,
    Copy = 10,
    ViewReshape = 11,
    ViewSqueeze = 12,
    ViewUnsqueeze = 13,
    /// The input's axes in another order.
    ViewPermute = 14,
    ViewSliceND = 15,
    /// The input grown along each axis by `before` and `after` elements of padding.
    Pad = 16,

    /// Rotary positional embedding over 1D positions.
    RoPE1D = 17,

    /// In-place KV cache append (scatter-write into existing cache tensor).
    SequenceAppend = 18,

    /// Grouped-query attention, over a KV cache or over a plain sequence.
    Attention = 19,

    /// Elementwise scalar-dtype cast (shape- and layout-preserving).
    ///
    /// Supported pairs: f32<->f16. Primary use case: bridging the f32 output of
    /// quantized matmul to f16 KV caches before `SequenceAppend`.
    ///
    Cast = 20,

    /// Single-output conditional region.
    If = 21,

    /// Single-carried-value loop region.
    Loop = 22,

    /// Real FFT over the last dimension (power-of-two length).
    RFFT = 23,

    /// Short-time Fourier transform (framing + window + real FFT).
    STFT = 24,

    /// Index of the maximum value along an axis (v1: last axis). Output dtype i32.
    ArgMax = 25,

    /// General scatter: `Gather` the other way round.
    Scatter = 26,
    /// General gather with TensorFlow-style `axis` / `batch_dims` semantics.
    Gather = 27,
    /// One input extent reified as an i32 one-element tensor.
    Dim = 28,
    /// Coordinate tensor with the input's shape, increasing along one axis.
    Iota = 29,

    /// The `k` largest (or smallest) values along an axis, and where they came
    /// from. Two outputs: values, then i32 indices.
    TopK = 30,
    Pool2D = 31,
    /// `a` where `cond` is nonzero, else `b`; all three broadcast together.
    Where = 32,
};

/// Which keys a query may attend to, as one interval: `[anchor - left, anchor +
/// span + right)` clipped to the valid key range, where `anchor` is the query
/// (its chunk start when `chunk > 0`) and `span` is `chunk` or 1.
pub const AttentionWindow = struct {
    pub const unbounded: u32 = std.math.maxInt(u32);

    /// Keys before the anchor, `unbounded` for no limit.
    left: u32 = unbounded,
    /// Keys after the anchor's span, `unbounded` for no limit. 0 is causal.
    right: u32 = unbounded,
    /// Anchor the interval at the query's chunk start instead of the query.
    chunk: u32 = 0,

    pub const full: AttentionWindow = .{};
    pub const causal: AttentionWindow = .{ .right = 0 };

    /// `n` keys before the query and `m` after it, the query included.
    pub fn sliding(n: u32, m: u32) AttentionWindow {
        return .{ .left = n, .right = m };
    }

    /// Every query in a chunk of `size` sees that chunk plus `n` keys before it.
    pub fn chunked(size: u32, n: u32) AttentionWindow {
        return .{ .left = n, .right = 0, .chunk = size };
    }

    pub fn isFull(self: AttentionWindow) bool {
        return self.chunk == 0 and self.left == unbounded and self.right == unbounded;
    }

    pub fn keys(self: AttentionWindow, query_pos: usize, kv_end: usize) struct { lo: usize, hi: usize } {
        const anchor: usize = if (self.chunk > 0) (query_pos / self.chunk) * self.chunk else query_pos;
        const span: usize = if (self.chunk > 0) self.chunk else 1;
        return .{
            .lo = anchor - @min(anchor, @as(usize, self.left)),
            .hi = @min(kv_end, anchor +| span +| @as(usize, self.right)),
        };
    }

    /// Widest key interval any one query can see; sizes per-row score scratch.
    pub fn maxKeys(self: AttentionWindow, kv_end: usize) usize {
        const span: usize = if (self.chunk > 0) self.chunk else 1;
        return @min(kv_end, @as(usize, self.left) +| span +| @as(usize, self.right));
    }

    /// How many consecutive queries share one key interval.
    pub fn sharedRows(self: AttentionWindow, t_q: usize) usize {
        if (self.chunk > 0) return @min(t_q, @as(usize, self.chunk));
        if (self.left == unbounded and self.right == unbounded) return t_q;
        return 1;
    }
};

pub const Op = union(OpTag) {
    /// out = alpha * (a @ b) + beta * out
    MatMul: struct { alpha: f32 = 1.0, beta: f32 = 0.0 },

    /// A gated activation is authored as a `Unary` feeding a `mul`; the compiler
    /// fuses the pair where it can (`opt/fuse_steps.zig`).
    ElemwiseBinary: struct { op: ElemwiseBinaryOp },
    Unary: struct { op: UnaryOp },
    Softmax: struct { axis: i32 },

    /// 1D convolution (NLC-style channel-last).
    ///
    /// Shapes:
    /// - x: [..., l_in, c_in]
    /// - w: [k, c_in/groups, c_out]
    /// - bias (optional): [c_out]
    /// - out: [..., l_out, c_out]
    Conv1D: struct {
        stride: usize = 1,
        dilation: usize = 1,
        pad_left: usize = 0,
        pad_right: usize = 0,
        pad_mode: PadMode = .zero,
        groups: usize = 1,
    },

    /// 2D convolution (NHWC-style channel-last).
    ///
    /// Shapes:
    /// - x: [..., h_in, w_in, c_in]
    /// - w: [k_h, k_w, c_in/groups, c_out]
    /// - bias (optional): [c_out]
    /// - out: [..., h_out, w_out, c_out]
    Conv2D: struct {
        stride_h: usize = 1,
        stride_w: usize = 1,
        dilation_h: usize = 1,
        dilation_w: usize = 1,
        pad_top: usize = 0,
        pad_bottom: usize = 0,
        pad_left: usize = 0,
        pad_right: usize = 0,
        pad_mode: PadMode = .zero,
        groups: usize = 1,
    },

    /// Normalize over the last dimensions (rank>=1; normalized_shape is required).
    /// out = ((x - mean) / sqrt(var + eps)) * gamma + beta
    LayerNorm: struct {
        eps: f32,
        normalized_shape: []const usize,
    },

    /// Normalize over the last dimensions (rank>=1; normalized_shape is required).
    /// out = (x / sqrt(mean(x^2) + eps)) * gamma + beta
    RMSNorm: struct {
        eps: f32,
        normalized_shape: []const usize,
    },

    Reduce: struct { op: ReduceOp, axis: ?i32 = null },
    Concat: struct { axis: i32 },

    Copy: void,

    /// View ops (lowered into materialization steps in v0).
    ViewReshape: struct {
        new_shape: []const Dim,
    },
    ViewSqueeze: struct { axis: i32 },
    ViewUnsqueeze: struct { axis: i32 },
    /// Output axis `i` is input axis `perm[i]`.
    ViewPermute: struct { perm: []const usize },
    ViewSliceND: struct {
        starts: []const Dim,
        lens: []const Dim,
    },
    /// Each axis grown by `before[i]` and `after[i]` elements: zeros, or the input
    /// mirrored at its edge without repeating it (`reflect`, as numpy's and
    /// PyTorch's), which needs both to be smaller than the axis.
    Pad: struct { before: []const usize, after: []const usize, mode: PadMode },

    /// Rotary positional embedding over head dimension using chunked-halves pairing.
    ///
    /// Inputs:
    /// - x:         [B, L, N, H] (f16/f32)
    /// - positions: [B, L] (i32)
    ///
    /// Output:
    /// - out:       [B, L, N, H]
    ///
    /// Semantics match:
    /// - pairs_total = floor(H/2)
    /// - split x into left=x[..., :pairs_total], right=x[..., pairs_total:2*pairs_total], pass=x[..., 2*pairs_total:]
    /// - rotate first floor(rope_proportion * pairs_total) pairs using
    ///   theta_i = positions * (scale_factor * base_frequency^(-2*i/H))
    RoPE1D: struct {
        base_frequency: f32,
        scale_factor: f32,
        rope_proportion: f32,
    },

    /// In-place KV cache append.
    ///
    /// Inputs:
    /// - cache:     [B, T, H_kv, D] (f16/f32)
    /// - new_kv:    [B, new_len, H_kv, D] (same dtype as cache)
    /// - end_index: [B] (i32)
    ///
    /// Output:
    /// - out:       [B, T, H_kv, D] (aliased mutation semantics)
    SequenceAppend: void,

    /// Grouped-query attention (GQA) over time-major K/V, dense or cached.
    ///
    /// Inputs:
    /// - q:         [B, L_q, H_q, D_k]
    /// - k:               [B, T, H_kv, D_k]
    /// - v:               [B, T, H_kv, D_v]
    /// - query_positions: [B, L_q] (i32) -- optional
    /// - kv_lengths:      [B] (i32)      -- optional
    /// - rel:             [B, H_q, L_q, P] (f32) -- optional
    /// - bias:            [1|B, 1|H_q, L_q, T] (f32) -- optional
    ///
    /// Output:
    /// - out:       [B, L_q, H_q, D_v]
    ///
    /// The optional inputs are independent and come in that order. K/V lengths
    /// default to T, and query positions to the LAST L_q of the T key slots
    /// (`T - L_q + row`), as FlashAttention aligns them: the row itself when
    /// L_q == T, and a chunk attending over cached history needs no positions.
    ///
    /// Score of query `i` (position `p_i`) against key `j`:
    ///   s = (q_i·k_j + rel[b, h, i, rel_zero_index + j - p_i]) * scale
    ///   s = cap * tanh(s / cap)            when attn_logits_soft_cap > 0
    ///   s += bias[b, h, i, j]
    /// A `rel` offset outside [0, P) adds nothing, so a table may be narrower than
    /// the window. `rel` carries relative-position terms (Transformer-XL /
    /// Conformer: `(q + v)·posᵀ`), `bias` what a window cannot express (padding).
    ///
    /// Semantics:
    /// - valid keys are in logical range [0, kv_lengths[b]), or [0, T) when absent
    /// - `window` is measured in absolute query positions
    /// - attn_logits_soft_cap == 0 means disabled
    /// - requires H_q % H_kv == 0
    Attention: struct {
        scale: f32,
        window: AttentionWindow,
        attn_logits_soft_cap: f32,
        has_query_positions: bool,
        has_kv_lengths: bool,
        has_rel: bool = false,
        has_bias: bool = false,
        rel_zero_index: usize = 0,

        pub fn inputCount(a: @This()) usize {
            return 3 + @as(usize, @intFromBool(a.has_query_positions)) + @as(usize, @intFromBool(a.has_kv_lengths)) +
                @as(usize, @intFromBool(a.has_rel)) + @as(usize, @intFromBool(a.has_bias));
        }
    },

    /// Elementwise scalar-dtype cast.
    Cast: struct { to_dtype: DType },

    /// Single-output conditional. Inputs: cond, then_value, else_value.
    If: struct { then_region: RegionId, else_region: RegionId },

    /// Loop region. Inputs: N carried inits (one per body-region output). The
    /// node produces N outputs (`output` + `extra_outputs`), each the final value
    /// of the corresponding carry. `cond_carry`, if set, names a carried index
    /// whose i32 [1] value is the continue predicate (early exit); `check_before`
    /// selects top-of-loop vs end-of-loop evaluation.
    Loop: struct {
        body_region: RegionId,
        static_max_trip_count: usize,
        cond_carry: ?usize = null,
        check_before: bool = true,
    },

    /// Real FFT over the last (power-of-two) dimension.
    ///
    /// Input:
    /// - x: [.., n_fft] real (f32), n_fft a power of two >= 4.
    ///
    /// Output:
    /// - out: [.., n_fft + 2] packed complex — one-sided bins `n_fft/2 + 1`
    ///   with real parts in `[0..bins)` and imaginary parts in `[bins..2*bins)`.
    RFFT: void,

    /// Short-time Fourier transform: frame the signal, apply the window, and
    /// run a real FFT per frame.
    ///
    /// Inputs:
    /// - signal: [batch, samples] real (f32)
    /// - window: [n_fft] real (f32) — already padded to n_fft by the caller
    ///
    /// Output:
    /// - out: [batch, num_frames, n_fft + 2] packed complex (real/imag halves,
    ///   same layout as RFFT).
    ///
    /// Framing: with `center`, the signal is reflect-padded by `n_fft/2` on each
    /// end (torch/NeMo default) and `num_frames = 1 + samples/hop_length`;
    /// otherwise `num_frames = 1 + (samples - n_fft)/hop_length`.
    STFT: struct {
        n_fft: usize,
        hop_length: usize,
        center: bool,
    },

    /// Index of max value along `axis` (v1: must be the last axis). Output i32,
    /// shape = input shape with `axis` removed (rank R-1; rank-1 input -> [1]).
    ArgMax: struct { axis: i32 },

    /// `data` with `updates` written where `Gather` with the same indices, axis and
    /// batch_dims would read. Inputs (data, indices i32, updates); `updates` has that
    /// gather's shape, and may leave out axes of length one. Which of two updates to
    /// one place wins is unspecified.
    Scatter: struct { axis: i32, batch_dims: usize },
    Gather: struct { axis: i32, batch_dims: usize },
    Dim: struct { axis: i32 },
    Iota: struct { axis: i32 },

    /// The `k` largest (`largest`) or smallest values along `axis`, with the index
    /// each came from. Two outputs — values (input dtype) then indices (i32) —
    /// both the input's shape with `axis` resized to `k`.
    ///
    /// Always sorted best-first, and ties resolve to the lowest index, so a result
    /// is a function of the input alone: no ordering flag can be set wrong, and CPU
    /// and GPU cannot disagree on a tie. `axis` accepts any value the rank allows,
    /// but lowering implements the LAST axis (transpose to reach another) — the
    /// same restriction `ArgMax` carries.
    TopK: struct { k: usize, axis: i32, largest: bool = true },
    Pool2D: @import("window.zig").Pool2D,
    /// Inputs: cond (i32), a, b (one dtype).
    Where: void,

    /// Each matrix of a rank-`rank` value transposed: its last two axes swapped, which
    /// matmuls fold away.
    pub fn transpose(rank: usize) Op {
        const perms = comptime blk: {
            var out: [Graph.MAX_RANK + 1][]const usize = @splat(&.{});
            for (2..out.len) |r| {
                var perm: [r]usize = undefined;
                for (&perm, 0..) |*p, axis| p.* = axis;
                std.mem.swap(usize, &perm[r - 2], &perm[r - 1]);
                const fixed = perm;
                out[r] = &fixed;
            }
            break :blk out;
        };
        return .{ .ViewPermute = .{ .perm = perms[rank] } };
    }

    pub fn isTranspose(self: Op) bool {
        return switch (self) {
            .ViewPermute => |p| p.perm.len >= 2 and p.perm.len <= Graph.MAX_RANK and
                std.mem.eql(usize, p.perm, transpose(p.perm.len).ViewPermute.perm),
            else => false,
        };
    }
};

/// Whether a matmul operand of `shape` is a stack of matrices rather than one.
pub fn isBatched(shape: []const usize) bool {
    for (shape[0 .. shape.len - 2]) |d| if (d != 1) return true;
    return false;
}

pub const InputArity = union(enum) {
    exact: usize,
    range: struct {
        min: usize,
        max: usize,
    },
    at_least: usize,

    pub fn allows(self: InputArity, input_count: usize) bool {
        return switch (self) {
            .exact => |v| input_count == v,
            .range => |v| input_count >= v.min and input_count <= v.max,
            .at_least => |v| input_count >= v,
        };
    }
};

pub fn opInputArity(op: Op) InputArity {
    return switch (op) {
        .MatMul => .{ .exact = 2 },
        .ElemwiseBinary => .{ .exact = 2 },
        .Unary => .{ .exact = 1 },
        .Softmax => .{ .exact = 1 },
        .Conv1D => .{ .range = .{ .min = 2, .max = 3 } },
        .Conv2D => .{ .range = .{ .min = 2, .max = 3 } },
        .LayerNorm => .{ .exact = 3 },
        .RMSNorm => .{ .exact = 3 },
        // q, k, v, [query_positions], [kv_lengths]
        .Attention => |a| .{ .exact = a.inputCount() },
        .Reduce => .{ .exact = 1 },
        .Concat => .{ .at_least = 1 },
        .Copy => .{ .exact = 1 },
        .ViewReshape => .{ .exact = 1 },
        .ViewSqueeze => .{ .exact = 1 },
        .ViewUnsqueeze => .{ .exact = 1 },
        .ViewPermute => .{ .exact = 1 },
        .Pad => .{ .exact = 1 },
        .ViewSliceND => .{ .exact = 1 },
        .RoPE1D => .{ .exact = 2 },
        .SequenceAppend => .{ .exact = 3 },
        .Cast => .{ .exact = 1 },
        .If => .{ .exact = 3 },
        .Loop => .{ .at_least = 1 },
        .RFFT => .{ .exact = 1 },
        .STFT => .{ .exact = 2 },
        // q, k, v, pos_emb, pos_bias_u, pos_bias_v, [mask]
        .ArgMax => .{ .exact = 1 },
        .Scatter => .{ .exact = 3 },
        .Gather => .{ .exact = 2 },
        .Pool2D => .{ .exact = 1 },
        .Where => .{ .exact = 3 },
        .Dim => .{ .exact = 1 },
        .Iota => .{ .exact = 1 },
        .TopK => .{ .exact = 1 },
    };
}

pub fn opInputCountValid(op: Op, input_count: usize) bool {
    const arity: InputArity = opInputArity(op);
    return arity.allows(input_count);
}

pub fn opTag(op: Op) OpTag {
    return std.meta.activeTag(op);
}

pub fn opId(op: Op) u16 {
    return @backingInt(opTag(op));
}

pub const Node = struct {
    op: Op,
    inputs: []ValueId,
    output: ValueId,
    /// Additional outputs beyond the primary `output`. Empty for all ops except
    /// a multi-carry `Loop` (whose i-th final carried tensor is exposed here as
    /// output i+1). Kept as a separate field so the 73 single-output call sites
    /// are unaffected.
    extra_outputs: []const ValueId = &[_]ValueId{},
};

pub const Region = struct {
    nodes: []Node,
    outputs: []ValueId,
};

pub const GraphError = error{ InvalidArgument, OutOfMemory };

pub const Graph = struct {
    arena: std.heap.ArenaAllocator,
    allocator: std.mem.Allocator,

    values: std.ArrayList(Value) = .empty,
    nodes: std.ArrayList(Node) = .empty,
    outputs: std.ArrayList(ValueId) = .empty,
    regions: std.ArrayList(Region) = .empty,
    active_region_nodes: std.ArrayList(Node) = .empty,
    active_region: bool = false,
    /// The free lengths this graph's values and view attributes refer to.
    dims: dim_mod.Table,

    const Self = @This();

    /// Maximum tensor rank the graph (and the storage/exec layers) support.
    pub const MAX_RANK: usize = dim_mod.max_rank;

    pub fn init(allocator: std.mem.Allocator) Self {
        const arena = std.heap.ArenaAllocator.init(allocator);
        return .{ .arena = arena, .allocator = allocator, .dims = .{ .gpa = allocator } };
    }

    pub fn deinit(self: *Self) void {
        self.values.deinit(self.allocator);
        self.nodes.deinit(self.allocator);
        self.outputs.deinit(self.allocator);
        for (self.regions.items) |region| {
            self.allocator.free(region.nodes);
            self.allocator.free(region.outputs);
        }
        self.regions.deinit(self.allocator);
        self.active_region_nodes.deinit(self.allocator);
        self.dims.deinit();
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn arenaAlloc(self: *Self) std.mem.Allocator {
        return self.arena.allocator();
    }

    pub fn dupeShape(self: *Self, shape: []const usize) GraphError![]const usize {
        if (shape.len == 0 or shape.len > MAX_RANK) return GraphError.InvalidArgument;
        const out: []usize = self.arenaAlloc().alloc(usize, shape.len) catch return GraphError.OutOfMemory;
        @memcpy(out, shape);
        return out;
    }

    /// Declare axis `axis` of input `id` free, under `name`.
    pub fn declareFree(self: *Self, id: ValueId, axis: usize, name: []const u8) (GraphError || dim_mod.Error)!void {
        if (id >= self.values.items.len) return error.InvalidArgument;
        const value = &self.values.items[id];
        if (value.producer != null or value.external != null or axis >= value.shape.len) return error.InvalidArgument;
        var shape = value.dims();
        shape.axes[axis] = try self.dims.declare(name, value.shape[axis]);
        value.formulas = try self.dupeFormulas(shape.slice());
    }

    /// `Value.formulas` for these axes.
    pub fn dupeFormulas(self: *Self, axes: []const Dim) error{OutOfMemory}![]const ?u32 {
        for (axes) |d| {
            if (d.formula != null) break;
        } else return &.{};
        const out = try self.arenaAlloc().alloc(?u32, axes.len);
        for (axes, out) |d, *formula| formula.* = d.formula;
        return out;
    }

    /// `axes` in the graph's arena, their formulas checked to be this graph's.
    fn dupeDims(self: *Self, axes: []const Dim) GraphError![]const Dim {
        if (axes.len == 0 or axes.len > MAX_RANK) return GraphError.InvalidArgument;
        for (axes) |d| if (d.formula) |f| if (f >= self.dims.exprs.items.len) return GraphError.InvalidArgument;
        return self.arenaAlloc().dupe(Dim, axes);
    }

    pub fn addValue(self: *Self) GraphError!ValueId {
        const id: ValueId = @intCast(self.values.items.len);
        self.values.append(self.allocator, .{}) catch return GraphError.OutOfMemory;
        return id;
    }

    pub fn addInput(self: *Self, dtype: DType, shape: []const usize) GraphError!ValueId {
        const id: ValueId = try self.addValue();
        const sh: []const usize = try self.dupeShape(shape);
        self.values.items[@intCast(id)] = .{ .dtype = dtype, .shape = sh };
        return id;
    }

    pub fn bindExternal(self: *Self, value: ValueId, external: ExternalId) GraphError!void {
        const idx: usize = @intCast(value);
        if (idx >= self.values.items.len) return GraphError.InvalidArgument;
        self.values.items[idx].external = external;
    }

    /// Bind `value` to a weight: `bindExternal` plus the promise that the bytes
    /// stay fixed for the program's lifetime, which is what lets the compiler
    /// repack it once instead of on every run.
    pub fn bindExternalParam(self: *Self, value: ValueId, external: ExternalId) GraphError!void {
        try self.bindExternal(value, external);
        self.values.items[@intCast(value)].external_is_param = true;
    }

    fn addNodeInternal(self: *Self, op: Op, inputs: []const ValueId) GraphError!ValueId {
        const out_id: ValueId = try self.addValue();

        const inputs_copy: []ValueId = self.arenaAlloc().alloc(ValueId, inputs.len) catch return GraphError.OutOfMemory;
        @memcpy(inputs_copy, inputs);

        const node: Node = .{ .op = op, .inputs = inputs_copy, .output = out_id };
        if (self.active_region) {
            self.active_region_nodes.append(self.allocator, node) catch return GraphError.OutOfMemory;
            // Mark the value as produced. The sentinel keeps package-export and
            // input-collection from misclassifying region-internal values as
            // public inputs; the actual node lives in active_region_nodes, not
            // in self.nodes, so the id isn't dereferenceable.
            self.values.items[@intCast(out_id)].producer = std.math.maxInt(NodeId);
        } else {
            const node_id: NodeId = @intCast(self.nodes.items.len);
            self.nodes.append(self.allocator, node) catch return GraphError.OutOfMemory;
            self.values.items[@intCast(out_id)].producer = node_id;
        }
        return out_id;
    }

    /// Like `addNodeInternal` but the node produces `n_outputs` values. Returns
    /// the (arena-owned) output id slice; `node.output` is outs[0] and the rest
    /// land in `node.extra_outputs`.
    fn addNodeMulti(self: *Self, op: Op, inputs: []const ValueId, n_outputs: usize) GraphError![]const ValueId {
        std.debug.assert(n_outputs >= 1);
        const outs: []ValueId = self.arenaAlloc().alloc(ValueId, n_outputs) catch return GraphError.OutOfMemory;
        for (outs) |*o| o.* = try self.addValue();

        const inputs_copy: []ValueId = self.arenaAlloc().alloc(ValueId, inputs.len) catch return GraphError.OutOfMemory;
        @memcpy(inputs_copy, inputs);

        const node: Node = .{ .op = op, .inputs = inputs_copy, .output = outs[0], .extra_outputs = outs[1..] };
        if (self.active_region) {
            self.active_region_nodes.append(self.allocator, node) catch return GraphError.OutOfMemory;
            for (outs) |o| self.values.items[@intCast(o)].producer = std.math.maxInt(NodeId);
        } else {
            const node_id: NodeId = @intCast(self.nodes.items.len);
            self.nodes.append(self.allocator, node) catch return GraphError.OutOfMemory;
            for (outs) |o| self.values.items[@intCast(o)].producer = node_id;
        }
        return outs;
    }

    /// Append a node whose output values already exist.
    ///
    /// The one op-agnostic way in: a caller that materializes a whole graph at once
    /// already knows every value id, so it has nothing to allocate. `Template.specialize`
    /// is that caller, and this is what keeps it from needing a case per op. The
    /// authoring `add*` helpers allocate their outputs as they go and cannot use it.
    pub fn appendNode(
        self: *Self,
        op: Op,
        inputs: []const ValueId,
        output: ValueId,
        extra_outputs: []const ValueId,
    ) GraphError!void {
        const inputs_copy: []ValueId = self.arenaAlloc().alloc(ValueId, inputs.len) catch return GraphError.OutOfMemory;
        @memcpy(inputs_copy, inputs);
        const extra_copy: []ValueId = self.arenaAlloc().alloc(ValueId, extra_outputs.len) catch return GraphError.OutOfMemory;
        @memcpy(extra_copy, extra_outputs);

        const node: Node = .{ .op = op, .inputs = inputs_copy, .output = output, .extra_outputs = extra_copy };
        if (self.active_region) {
            self.active_region_nodes.append(self.allocator, node) catch return GraphError.OutOfMemory;
            // See `addNodeInternal`: a region's nodes do not live in `self.nodes`, so the
            // producer id is a sentinel that only says "not a public input".
            self.values.items[@intCast(output)].producer = std.math.maxInt(NodeId);
            for (extra_copy) |o| self.values.items[@intCast(o)].producer = std.math.maxInt(NodeId);
        } else {
            const node_id: NodeId = @intCast(self.nodes.items.len);
            self.nodes.append(self.allocator, node) catch return GraphError.OutOfMemory;
            self.values.items[@intCast(output)].producer = node_id;
            for (extra_copy) |o| self.values.items[@intCast(o)].producer = node_id;
        }
    }

    /// The most recently appended node — the active region's last node while a
    /// region is open, otherwise the graph's last node. Lets the authoring
    /// `Builder` infer the node it just added. Null if none exists in scope.
    pub fn lastNode(self: *const Self) ?Node {
        const nodes = self.currentNodes();
        return if (nodes.len == 0) null else nodes[nodes.len - 1];
    }

    /// Whether any node takes `id` as an input.
    pub fn isRead(self: *const Self, id: ValueId) bool {
        for (self.regions.items) |region| if (reads(region.nodes, id)) return true;
        return reads(self.nodes.items, id) or reads(self.active_region_nodes.items, id);
    }

    fn reads(nodes: []const Node, id: ValueId) bool {
        for (nodes) |node| if (std.mem.indexOfScalar(ValueId, node.inputs, id) != null) return true;
        return false;
    }

    /// The node list appends go to: the active region's while one is open.
    pub fn currentNodes(self: *const Self) []const Node {
        return if (self.active_region) self.active_region_nodes.items else self.nodes.items;
    }

    pub fn beginRegion(self: *Self) GraphError!void {
        if (self.active_region) return GraphError.InvalidArgument;
        self.active_region_nodes.clearRetainingCapacity();
        self.active_region = true;
    }

    pub fn endRegion(self: *Self, outputs_in: []const ValueId) GraphError!RegionId {
        if (!self.active_region) return GraphError.InvalidArgument;
        if (outputs_in.len == 0) return GraphError.InvalidArgument;

        const nodes_slice: []Node = self.active_region_nodes.toOwnedSlice(self.allocator) catch return GraphError.OutOfMemory;
        errdefer self.allocator.free(nodes_slice);
        const outputs_slice: []ValueId = self.allocator.dupe(ValueId, outputs_in) catch return GraphError.OutOfMemory;
        errdefer self.allocator.free(outputs_slice);

        const id: RegionId = @intCast(self.regions.items.len);
        self.regions.append(self.allocator, .{ .nodes = nodes_slice, .outputs = outputs_slice }) catch return GraphError.OutOfMemory;
        self.active_region = false;
        return id;
    }

    pub fn addIf(self: *Self, cond: ValueId, then_region: RegionId, else_region: RegionId) GraphError!ValueId {
        const then_idx: usize = @intCast(then_region);
        const else_idx: usize = @intCast(else_region);
        if (then_idx >= self.regions.items.len or else_idx >= self.regions.items.len) return GraphError.InvalidArgument;
        if (self.regions.items[then_idx].outputs.len != 1 or self.regions.items[else_idx].outputs.len != 1) return GraphError.InvalidArgument;
        return self.addNodeInternal(
            .{ .If = .{ .then_region = then_region, .else_region = else_region } },
            &[_]ValueId{ cond, self.regions.items[then_idx].outputs[0], self.regions.items[else_idx].outputs[0] },
        );
    }

    pub fn addLoop(self: *Self, carried_init: ValueId, body_region: RegionId, static_max_trip_count: usize) GraphError!ValueId {
        const outs = try self.addLoopMulti(&[_]ValueId{carried_init}, body_region, static_max_trip_count, null, true);
        return outs[0];
    }

    /// Multi-carry loop. `carried_inits[i]` pairs with body-region output i; the
    /// returned slice holds the N final carried values. `cond_carry`, if set,
    /// names the carry index used as the i32 [1] continue predicate.
    pub fn addLoopMulti(
        self: *Self,
        carried_inits: []const ValueId,
        body_region: RegionId,
        static_max_trip_count: usize,
        cond_carry: ?usize,
        check_before: bool,
    ) GraphError![]const ValueId {
        const body_idx: usize = @intCast(body_region);
        if (body_idx >= self.regions.items.len) return GraphError.InvalidArgument;
        const n = carried_inits.len;
        if (n == 0 or self.regions.items[body_idx].outputs.len != n or static_max_trip_count == 0) return GraphError.InvalidArgument;
        if (cond_carry) |ci| {
            if (ci >= n) return GraphError.InvalidArgument;
        }
        return self.addNodeMulti(.{ .Loop = .{
            .body_region = body_region,
            .static_max_trip_count = static_max_trip_count,
            .cond_carry = cond_carry,
            .check_before = check_before,
        } }, carried_inits, n);
    }

    pub fn addMatMul(self: *Self, a: ValueId, b: ValueId, alpha: f32, beta: f32) GraphError!ValueId {
        return self.addNodeInternal(.{ .MatMul = .{ .alpha = alpha, .beta = beta } }, &[_]ValueId{ a, b });
    }

    pub fn addElemwiseBinary(self: *Self, op: ElemwiseBinaryOp, a: ValueId, b: ValueId) GraphError!ValueId {
        return self.addNodeInternal(.{ .ElemwiseBinary = .{ .op = op } }, &[_]ValueId{ a, b });
    }

    pub fn addUnary(self: *Self, op: UnaryOp, a: ValueId) GraphError!ValueId {
        return self.addNodeInternal(.{ .Unary = .{ .op = op } }, &[_]ValueId{a});
    }

    pub fn addWhere(self: *Self, cond: ValueId, a: ValueId, b: ValueId) GraphError!ValueId {
        return self.addNodeInternal(.Where, &[_]ValueId{ cond, a, b });
    }

    /// Softmax over the specified axis (negative axes are allowed).
    /// - axis == -1 => last dimension
    pub fn addSoftmax(self: *Self, a: ValueId, axis: i32) GraphError!ValueId {
        return self.addNodeInternal(.{ .Softmax = .{ .axis = axis } }, &[_]ValueId{a});
    }

    pub fn addConv1D(
        self: *Self,
        x: ValueId,
        w: ValueId,
        bias: ?ValueId,
        stride: usize,
        dilation: usize,
        pad_left: usize,
        pad_right: usize,
        groups: usize,
    ) GraphError!ValueId {
        return self.addConv1DWithPadMode(x, w, bias, stride, dilation, pad_left, pad_right, .zero, groups);
    }

    pub fn addConv1DWithPadMode(
        self: *Self,
        x: ValueId,
        w: ValueId,
        bias: ?ValueId,
        stride: usize,
        dilation: usize,
        pad_left: usize,
        pad_right: usize,
        pad_mode: PadMode,
        groups: usize,
    ) GraphError!ValueId {
        const op: Op = .{ .Conv1D = .{
            .stride = stride,
            .dilation = dilation,
            .pad_left = pad_left,
            .pad_right = pad_right,
            .pad_mode = pad_mode,
            .groups = groups,
        } };
        if (bias) |b| {
            return self.addNodeInternal(op, &[_]ValueId{ x, w, b });
        }
        return self.addNodeInternal(op, &[_]ValueId{ x, w });
    }

    pub fn addConv2D(
        self: *Self,
        x: ValueId,
        w: ValueId,
        bias: ?ValueId,
        stride_h: usize,
        stride_w: usize,
        dilation_h: usize,
        dilation_w: usize,
        pad_top: usize,
        pad_bottom: usize,
        pad_left: usize,
        pad_right: usize,
        groups: usize,
    ) GraphError!ValueId {
        return self.addConv2DWithPadMode(x, w, bias, stride_h, stride_w, dilation_h, dilation_w, pad_top, pad_bottom, pad_left, pad_right, .zero, groups);
    }

    pub fn addConv2DWithPadMode(
        self: *Self,
        x: ValueId,
        w: ValueId,
        bias: ?ValueId,
        stride_h: usize,
        stride_w: usize,
        dilation_h: usize,
        dilation_w: usize,
        pad_top: usize,
        pad_bottom: usize,
        pad_left: usize,
        pad_right: usize,
        pad_mode: PadMode,
        groups: usize,
    ) GraphError!ValueId {
        const op: Op = .{ .Conv2D = .{
            .stride_h = stride_h,
            .stride_w = stride_w,
            .dilation_h = dilation_h,
            .dilation_w = dilation_w,
            .pad_top = pad_top,
            .pad_bottom = pad_bottom,
            .pad_left = pad_left,
            .pad_right = pad_right,
            .pad_mode = pad_mode,
            .groups = groups,
        } };
        if (bias) |b| {
            return self.addNodeInternal(op, &[_]ValueId{ x, w, b });
        }
        return self.addNodeInternal(op, &[_]ValueId{ x, w });
    }

    pub fn addLayerNorm(self: *Self, x: ValueId, gamma: ValueId, beta: ValueId, eps: f32, normalized_shape: []const usize) GraphError!ValueId {
        const ns: []const usize = try self.dupeShape(normalized_shape);
        return self.addNodeInternal(.{ .LayerNorm = .{ .eps = eps, .normalized_shape = ns } }, &[_]ValueId{ x, gamma, beta });
    }

    pub fn addRMSNorm(self: *Self, x: ValueId, gamma: ValueId, beta: ValueId, eps: f32, normalized_shape: []const usize) GraphError!ValueId {
        const ns: []const usize = try self.dupeShape(normalized_shape);
        return self.addNodeInternal(.{ .RMSNorm = .{ .eps = eps, .normalized_shape = ns } }, &[_]ValueId{ x, gamma, beta });
    }

    /// Index of the max value along `axis` (v1: last axis). Output dtype i32.
    pub fn addArgMax(self: *Self, x: ValueId, axis: i32) GraphError!ValueId {
        return self.addNodeInternal(.{ .ArgMax = .{ .axis = axis } }, &[_]ValueId{x});
    }

    /// `k` best values along `axis` and their indices: `.{ values, indices }`.
    pub fn addTopK(self: *Self, x: ValueId, k: usize, axis: i32, largest: bool) GraphError![]const ValueId {
        if (k == 0) return GraphError.InvalidArgument;
        return self.addNodeMulti(.{ .TopK = .{ .k = k, .axis = axis, .largest = largest } }, &[_]ValueId{x}, 2);
    }

    /// `data` with `updates` written at `indices`; see `Op.Scatter`.
    pub fn addScatter(self: *Self, data: ValueId, indices: ValueId, updates: ValueId, axis: i32, batch_dims: usize) GraphError!ValueId {
        return self.addNodeInternal(.{ .Scatter = .{ .axis = axis, .batch_dims = batch_dims } }, &[_]ValueId{ data, indices, updates });
    }

    /// Grouped-query attention; see `Op.Attention`. The optional inputs are
    /// independent and appended to the input list in their field order.
    pub fn addAttention(
        self: *Self,
        q: ValueId,
        k: ValueId,
        v: ValueId,
        extra: AttentionInputs(ValueId),
        scale: f32,
        window: AttentionWindow,
        attn_logits_soft_cap: f32,
    ) GraphError!ValueId {
        const op: Op = .{ .Attention = .{
            .scale = scale,
            .window = window,
            .attn_logits_soft_cap = attn_logits_soft_cap,
            .has_query_positions = extra.query_positions != null,
            .has_kv_lengths = extra.kv_lengths != null,
            .has_rel = extra.rel != null,
            .has_bias = extra.bias != null,
            .rel_zero_index = extra.rel_zero_index,
        } };
        var inputs: [7]ValueId = undefined;
        inputs[0..3].* = .{ q, k, v };
        var n: usize = 3;
        inline for (.{ extra.query_positions, extra.kv_lengths, extra.rel, extra.bias }) |maybe| if (maybe) |id| {
            inputs[n] = id;
            n += 1;
        };
        return self.addNodeInternal(op, inputs[0..n]);
    }

    pub fn addRelu(self: *Self, a: ValueId) GraphError!ValueId {
        return self.addUnary(.relu, a);
    }

    pub fn addReduce(self: *Self, op: ReduceOp, a: ValueId) GraphError!ValueId {
        return self.addNodeInternal(.{ .Reduce = .{ .op = op, .axis = null } }, &[_]ValueId{a});
    }

    pub fn addReduceAxis(self: *Self, op: ReduceOp, a: ValueId, axis: i32) GraphError!ValueId {
        return self.addNodeInternal(.{ .Reduce = .{ .op = op, .axis = axis } }, &[_]ValueId{a});
    }

    pub fn addConcat(self: *Self, inputs: []const ValueId, axis: i32) GraphError!ValueId {
        if (inputs.len == 0 or inputs.len > MAX_CONCAT_INPUTS) return GraphError.InvalidArgument;
        return self.addNodeInternal(.{ .Concat = .{ .axis = axis } }, inputs);
    }

    pub fn addCopy(self: *Self, a: ValueId) GraphError!ValueId {
        return self.addNodeInternal(.Copy, &[_]ValueId{a});
    }

    pub fn addPool2D(self: *Self, x: ValueId, opts: @import("window.zig").Pool2D) GraphError!ValueId {
        return self.addNodeInternal(.{ .Pool2D = opts }, &.{x});
    }

    pub fn addGather(self: *Self, data: ValueId, indices: ValueId, axis: i32, batch_dims: usize) GraphError!ValueId {
        return self.addNodeInternal(.{ .Gather = .{ .axis = axis, .batch_dims = batch_dims } }, &[_]ValueId{ data, indices });
    }

    pub fn addDim(self: *Self, input: ValueId, axis: i32) GraphError!ValueId {
        return self.addNodeInternal(.{ .Dim = .{ .axis = axis } }, &[_]ValueId{input});
    }

    pub fn addIota(self: *Self, shape_like: ValueId, axis: i32) GraphError!ValueId {
        return self.addNodeInternal(.{ .Iota = .{ .axis = axis } }, &[_]ValueId{shape_like});
    }

    pub fn addRoPE1D(
        self: *Self,
        x: ValueId,
        positions: ValueId,
        base_frequency: f32,
        scale_factor: f32,
        rope_proportion: f32,
    ) GraphError!ValueId {
        return self.addNodeInternal(
            .{ .RoPE1D = .{
                .base_frequency = base_frequency,
                .scale_factor = scale_factor,
                .rope_proportion = rope_proportion,
            } },
            &[_]ValueId{ x, positions },
        );
    }

    pub fn addSequenceAppend(
        self: *Self,
        cache: ValueId,
        new_kv: ValueId,
        end_index: ValueId,
    ) GraphError!ValueId {
        return self.addNodeInternal(
            .SequenceAppend,
            &[_]ValueId{ cache, new_kv, end_index },
        );
    }

    pub fn addCast(self: *Self, x: ValueId, to_dtype: DType) GraphError!ValueId {
        return self.addNodeInternal(.{ .Cast = .{ .to_dtype = to_dtype } }, &[_]ValueId{x});
    }

    pub fn addRFFT(self: *Self, x: ValueId) GraphError!ValueId {
        return self.addNodeInternal(.RFFT, &[_]ValueId{x});
    }

    pub fn addSTFT(
        self: *Self,
        signal: ValueId,
        window: ValueId,
        n_fft: usize,
        hop_length: usize,
        center: bool,
    ) GraphError!ValueId {
        if (n_fft == 0 or hop_length == 0) return GraphError.InvalidArgument;
        return self.addNodeInternal(
            .{ .STFT = .{ .n_fft = n_fft, .hop_length = hop_length, .center = center } },
            &[_]ValueId{ signal, window },
        );
    }

    pub fn addViewReshape(self: *Self, a: ValueId, new_shape: []const usize) GraphError!ValueId {
        var buf: [MAX_RANK]Dim = undefined;
        return self.addViewReshapeDims(a, try fixedDims(&buf, new_shape));
    }

    /// Reshape to axes that may be free.
    pub fn addViewReshapeDims(self: *Self, a: ValueId, new_shape: []const Dim) GraphError!ValueId {
        return self.addNodeInternal(.{ .ViewReshape = .{ .new_shape = try self.dupeDims(new_shape) } }, &.{a});
    }

    pub fn addViewSqueeze(self: *Self, a: ValueId, axis: i32) GraphError!ValueId {
        return self.addNodeInternal(.{ .ViewSqueeze = .{ .axis = axis } }, &[_]ValueId{a});
    }

    pub fn addViewUnsqueeze(self: *Self, a: ValueId, axis: i32) GraphError!ValueId {
        return self.addNodeInternal(.{ .ViewUnsqueeze = .{ .axis = axis } }, &[_]ValueId{a});
    }

    pub fn addViewPermute(self: *Self, a: ValueId, perm: []const usize) GraphError!ValueId {
        if (perm.len == 0 or perm.len > MAX_RANK) return GraphError.InvalidArgument;
        return self.addNodeInternal(.{ .ViewPermute = .{ .perm = try self.dupeShape(perm) } }, &[_]ValueId{a});
    }

    pub fn addPad(self: *Self, a: ValueId, before: []const usize, after: []const usize, mode: PadMode) GraphError!ValueId {
        if (before.len == 0 or before.len != after.len or before.len > MAX_RANK) return GraphError.InvalidArgument;
        return self.addNodeInternal(
            .{ .Pad = .{ .before = try self.dupeShape(before), .after = try self.dupeShape(after), .mode = mode } },
            &[_]ValueId{a},
        );
    }

    pub fn addViewSliceND(self: *Self, a: ValueId, starts: []const usize, lens: []const usize) GraphError!ValueId {
        var start_buf: [MAX_RANK]Dim = undefined;
        var len_buf: [MAX_RANK]Dim = undefined;
        return self.addViewSliceDims(a, try fixedDims(&start_buf, starts), try fixedDims(&len_buf, lens));
    }

    /// Slice by starts and lengths that may be free.
    pub fn addViewSliceDims(self: *Self, a: ValueId, starts: []const Dim, lens: []const Dim) GraphError!ValueId {
        if (starts.len != lens.len) return GraphError.InvalidArgument;
        return self.addNodeInternal(
            .{ .ViewSliceND = .{ .starts = try self.dupeDims(starts), .lens = try self.dupeDims(lens) } },
            &.{a},
        );
    }

    fn fixedDims(buf: *[MAX_RANK]Dim, sizes: []const usize) GraphError![]const Dim {
        if (sizes.len > MAX_RANK) return GraphError.InvalidArgument;
        for (sizes, buf[0..sizes.len]) |size, *d| d.* = .fixed(size);
        return buf[0..sizes.len];
    }

    pub fn addViewSlice2D(self: *Self, a: ValueId, start0: usize, len0: usize, start1: usize, len1: usize) GraphError!ValueId {
        return self.addViewSliceND(a, &[_]usize{ start0, start1 }, &[_]usize{ len0, len1 });
    }

    pub fn setOutputs(self: *Self, outs: []const ValueId) GraphError!void {
        self.outputs.clearRetainingCapacity();
        self.outputs.appendSlice(self.allocator, outs) catch return GraphError.OutOfMemory;
    }
};

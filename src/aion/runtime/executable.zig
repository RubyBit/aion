// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");
const types = @import("../backend/types.zig");
const broadcast = @import("../backend/broadcast.zig");

pub const TensorId = u32;
pub const BlockId = u32;
const MAX_RANK: usize = 8;
const MAX_CONCAT_INPUTS: usize = 16;
pub const MAX_CONTROL_OUTPUTS: usize = 16;
pub const MAX_LOOP_CARRIED: usize = 16;

/// Physical execution location chosen by the placement pass.
///
/// Backend kind only: a program is compiled for one device and executed by the
/// session bound to it, so nothing here distinguishes two adapters of the same
/// kind. Running one model across several GPUs needs tensor ownership to be
/// per-device first — until that exists, an adapter index here would validate
/// nothing and imply support that is not present.
pub const Placement = struct {
    kind: types.BackendKind = .cpu,

    pub fn eql(a: Placement, b: Placement) bool {
        return a.kind == b.kind;
    }
};

/// `c = alpha * a @ b + beta * c`. A is `a` as stored, unless lowering folded a
/// K-keeping permute of it in (`graph/program/matmul_folds.zig`): then row `m` of
/// batch `n` starts at element `n * a_strides.batch + m * a_strides.row` of `a`.
pub const StepMatMul = struct {
    c: TensorId,
    a: TensorId,
    b: TensorId,
    alpha: f32,
    beta: f32,
    a_strides: ?AStrides = null,

    pub const AStrides = struct { batch: usize, row: usize };
};
/// What a `Map` step computes for each output element from the same element of
/// each operand. Operands broadcast against the output, right-aligned.
pub const MapOp = union(enum) {
    /// `op(a)`, over f32 or f16.
    unary: types.UnaryOp,
    /// `op(a, b)`. A comparison writes i32 1 or 0; the rest keep the operands' dtype.
    binary: types.ElemwiseBinaryOp,
    /// `act(a) * b`: an activation the compiler fused into the multiply it feeds.
    gate: types.UnaryOp,
    /// `a` where `cond` is nonzero, else `b`. `cond` is i32.
    where,
    /// `a` converted to the output's dtype, between any of f32, f16 and i32. A
    /// float becomes an integer rounded half away from zero, clamped to i32.
    cast,

    pub fn arity(self: MapOp) usize {
        return switch (self) {
            .unary, .cast => 1,
            .binary, .gate => 2,
            .where => 3,
        };
    }
};

/// One elementwise op over up to three operands, `in[0..op.arity()]`.
pub const StepMap = struct {
    op: MapOp,
    out: TensorId,
    in: [3]TensorId,
    /// How the operands line up with the output. Shapes are fixed once a program
    /// is compiled, so the compiler works this out and executions only read it.
    walk: broadcast.Walk,

    /// The step for `op` from the shapes of `out` and of the operands, in order.
    pub fn init(op: MapOp, out: TensorId, in: [3]TensorId, out_shape: []const usize, in_shapes: []const []const usize) error{TooLarge}!StepMap {
        std.debug.assert(in_shapes.len == op.arity());
        return .{ .op = op, .out = out, .in = in, .walk = try broadcast.Walk.of(out_shape, in_shapes) };
    }

    pub fn inputs(self: *const StepMap) []const TensorId {
        return self.in[0..self.op.arity()];
    }
};
/// Softmax over the last axis; lowering moves any other axis there.
pub const StepSoftmax = struct { out: TensorId, a: TensorId };
pub const StepConv1D = struct {
    out: TensorId,
    x: TensorId,
    w: TensorId,
    bias: ?TensorId,
    stride: usize,
    dilation: usize,
    pad_left: usize,
    pad_right: usize,
    pad_mode: types.PadMode,
    groups: usize,
};
pub const StepPool2D = struct { out: TensorId, x: TensorId, opts: @import("../graph/window.zig").Pool2D };

pub const StepConv2D = struct {
    out: TensorId,
    x: TensorId,
    w: TensorId,
    bias: ?TensorId,
    stride_h: usize,
    stride_w: usize,
    dilation_h: usize,
    dilation_w: usize,
    pad_top: usize,
    pad_bottom: usize,
    pad_left: usize,
    pad_right: usize,
    pad_mode: types.PadMode,
    groups: usize,
};
pub const StepLayerNorm = struct { out: TensorId, x: TensorId, gamma: TensorId, beta: TensorId, eps: f32 };
/// `residual` folds a residual add into the apply pass: `out = residual + rmsnorm(x)*gamma
/// + beta`. It is a SCHEDULE, not a meaning — `opt/fuse_steps.zig` sets it from a
/// lowered norm-then-add pair, and no graph op or on-disk record mentions it, so one
/// `.aion` can still compile to a different schedule per backend.
///
/// When present, residual / x / out are identically shaped: the rowwise kernel contract,
/// enforced by `validateStep` rather than by the step being its own tag. A configuration of the norm, not a second
/// norm — which is what keeps residual, scale and the LayerNorm variants from becoming a
/// tag per combination.
pub const StepRMSNorm = struct {
    out: TensorId,
    x: TensorId,
    gamma: TensorId,
    beta: TensorId,
    eps: f32,
    residual: ?TensorId = null,
};
/// Grouped-query attention; see `graph.Op.Attention`.
///
/// Optional query positions and K/V lengths are independent.
/// `graph.Op.Attention`, whose doc gives the score. `rel` is `[B, H_q, L_q, P]`,
/// `bias` `[1|B, 1|H_q, L_q, T]`.
pub const StepAttention = struct {
    out: TensorId,
    q: TensorId,
    k: TensorId,
    v: TensorId,
    query_positions: ?TensorId,
    kv_lengths: ?TensorId,
    rel: ?TensorId = null,
    bias: ?TensorId = null,
    rel_zero_index: u32 = 0,
    scale: f32,
    window: @import("../graph/graph.zig").AttentionWindow,
    attn_logits_soft_cap: f32,
};
/// `op` over the middle axis of `a` seen as `[outer, len, inner]`, into `out` seen
/// as `[outer, inner]`: a whole-tensor reduce is `[1, n, 1]`, a last-axis one
/// `[rows, cols, 1]`. Shapes are fixed once a program is compiled, so the compiler
/// works the three out; each fits 32 bits, as both backends index in.
pub const StepReduce = struct {
    op: types.ReduceOp,
    out: TensorId,
    a: TensorId,
    outer: u32,
    len: u32,
    inner: u32,
};
/// ArgMax over the last axis: out (i32) = index of max of a along it.
pub const StepArgMax = struct { out: TensorId, a: TensorId };
/// The `k` best values along the last axis and the index each came from, both
/// sorted best-first with ties going to the lowest index.
pub const StepTopK = struct { values: TensorId, indices: TensorId, a: TensorId, k: usize, largest: bool };
/// Write `updates` into `data` where a `StepGatherND` of the same axis, batch_dims
/// and indices would read. `data` is the output as well: lowering copies it first
/// when something else still needs what it held.
pub const StepScatter = struct { data: TensorId, indices: TensorId, updates: TensorId, axis: u8, batch_dims: u8 };
pub const StepConcatScalar = struct { out: TensorId, axis: usize, input_count: u8, inputs: [MAX_CONCAT_INPUTS]TensorId };
pub const StepCopy = struct { dst: TensorId, src: TensorId };

/// Gather rows from a 2D table using i32 indices.
///
/// Shapes:
/// - table:   [V, D] (f16/f32)
/// - indices: [B, L] (i32)
/// - out:     [B, L, D]
pub const StepGatherRows = struct { out: TensorId, table: TensorId, indices: TensorId };

/// Rotary positional embedding over 1D positions.
///
/// Shapes:
/// - x:         [B, L, N, H] (f16/f32)
/// - positions: [B, L] (i32)
/// - out:       [B, L, N, H]
pub const StepRoPE1D = struct {
    out: TensorId,
    x: TensorId,
    positions: TensorId,
    base_frequency: f32,
    scale_factor: f32,
    rope_proportion: f32,
};

/// General row gather. The first implementation supports the canonical
/// `axis == batch_dims` forms used by embeddings and batched sequence pooling.
/// General gather: `out = data[:axis] ++ indices[batch_dims:] ++ data[axis+1:]`.
/// The row/embedding steps above cover the large (possibly chunked) tables; this one
/// covers every remaining axis/batch_dims/rank combination.
pub const StepGatherND = struct {
    out: TensorId,
    data: TensorId,
    indices: TensorId,
    axis: u8,
    batch_dims: u8,
};

pub const StepGather = struct {
    out: TensorId,
    data: TensorId,
    indices: TensorId,
    axis: u8,
    batch_dims: u8,
};

/// In-place KV cache append.
///
/// Shapes:
/// - cache:     [B, T, H_kv, D] (f16/f32), written in-place
/// - new_kv:    [B, new_len, H_kv, D] (f16/f32), read-only
/// - end_index: [B] (i32), per-batch append start offsets
pub const StepSequenceAppend = struct {
    cache: TensorId,
    new_kv: TensorId,
    /// The append position, consumed as a device buffer by any backend that
    /// implements this op. Cache capacity is settled before specialization
    /// (see `Model.settleSequenceCaches`), so nothing reads it on the host.
    end_index: TensorId,
};

/// Matmul with B conceptually transposed: C[m,n] = sum_k A[m,k] * B[n,k].
///
/// Shapes:
/// - a: f32 `[.., M, K]`, `K` filled up to whole blocks when B is quantized, or read
///   through strides as `StepMatMul`'s; f16 with an f16 B.
/// - b: f32 or f16 `[N, K]`, or q8_0 `[.., N, K]` blocked along K. Its batch axes are
///   right-aligned against C's and broadcast, as `StepMatMul`'s.
/// - c: `[.., M, N]`, of A's dtype.
pub const StepMatMulNT = struct {
    c: TensorId,
    a: TensorId,
    b: TensorId,
    alpha: f32,
    beta: f32,
    a_strides: ?StepMatMul.AStrides = null,
};

/// Branch control flow over a scalar i32 predicate (`0=false`, non-zero=true`).
///
/// Both branch blocks are expected to materialize `output_count` tensors with
/// identical dtype/shape/layout. After the selected block runs, selected branch
/// result buffers are swapped into `outputs` when the store supports no-copy
/// swapping. This preserves SSA-style branch-local outputs without copying data.
pub const StepIf = struct {
    cond: TensorId,
    then_block: BlockId,
    else_block: BlockId,
    output_count: u8,
    outputs: [MAX_CONTROL_OUTPUTS]TensorId,
    then_outputs: [MAX_CONTROL_OUTPUTS]TensorId,
    else_outputs: [MAX_CONTROL_OUTPUTS]TensorId,
};

/// Loop control flow with fixed storage and shape-invariant carried tensors.
///
/// The body writes next-state tensors into `body_carried_outputs`. After each
/// body iteration, those tensors are swapped with `carried`, so the next
/// iteration sees the new state without copying the tensor contents. Swapping
/// the buffers also leaves the body output tensors available as scratch storage
/// for the next iteration.
pub const StepLoop = struct {
    trip_count: ?TensorId,
    static_max_trip_count: usize,
    cond: ?TensorId,
    check_before: bool,
    body_block: BlockId,
    carried_count: u8,
    carried: [MAX_LOOP_CARRIED]TensorId,
    body_carried_outputs: [MAX_LOOP_CARRIED]TensorId,
};

pub const StepRFFT = struct {
    out: TensorId,
    x: TensorId,
    /// Real FFT length (power of two); equals the input's last dimension.
    n_fft: usize,
};

pub const StepSTFT = struct {
    out: TensorId,
    signal: TensorId,
    window: TensorId,
    n_fft: usize,
    hop_length: usize,
    center: bool,
    num_frames: usize,
};

/// View materializations (scalar only in v0).
pub const StepReshapeScalar = struct { dst: TensorId, src: TensorId };

/// `dst` materializes a strided view of `src`. Along `dst` axis `d` (outermost
/// first), coordinate `c` reads source coordinate `c - before[d]` of an axis of
/// `extent[d]` elements `stride[d]` apart, counted from element `base`. A
/// coordinate outside `[0, extent[d])` is padding: zero, or reflected back inside.
/// Slices, permutations and padding are all this, and `init` merges the axes a
/// view keeps contiguous, so a slice of whole rows is one long run.
pub const StepView = struct {
    dst: TensorId,
    src: TensorId,
    pad: types.PadMode = .zero,
    rank: u8,
    base: u32,
    dims: [MAX_RANK]u32,
    stride: [MAX_RANK]u32,
    before: [MAX_RANK]u32,
    extent: [MAX_RANK]u32,

    /// One axis of a view, before merging. `extent` is the readable source run;
    /// for an axis with no padding it is `dim`.
    pub const Axis = struct { dim: usize, stride: usize, before: usize = 0, extent: usize };

    /// `axes` outermost first. Fails when an index would not fit 32 bits, which is
    /// what both backends address in.
    pub fn init(dst: TensorId, src: TensorId, pad: types.PadMode, base: usize, axes: []const Axis) error{TooLarge}!StepView {
        var merged: [MAX_RANK]Axis = undefined;
        var rank: usize = 0;
        var total: usize = 1;
        var last: usize = base;
        for (axes) |a| {
            const whole = a.before == 0 and a.extent == a.dim;
            total = std.math.mul(usize, total, a.dim) catch return error.TooLarge;
            last = std.math.add(usize, last, (std.math.mul(usize, a.extent -| 1, a.stride) catch return error.TooLarge)) catch return error.TooLarge;
            // An axis of one unpadded element always reads coordinate 0.
            if (whole and a.dim == 1) continue;
            if (rank > 0) {
                const prev = &merged[rank - 1];
                if (whole and prev.before == 0 and prev.extent == prev.dim and prev.stride == a.stride * a.dim) {
                    prev.dim *= a.dim;
                    prev.extent = prev.dim;
                    prev.stride = a.stride;
                    continue;
                }
            }
            merged[rank] = a;
            rank += 1;
        }
        if (rank == 0) {
            merged[0] = .{ .dim = 1, .stride = 1, .extent = 1 };
            rank = 1;
        }
        if (total > std.math.maxInt(u32) or last > std.math.maxInt(u32)) return error.TooLarge;
        var s: StepView = .{ .dst = dst, .src = src, .pad = pad, .rank = @intCast(rank), .base = @intCast(base), .dims = @splat(1), .stride = @splat(0), .before = @splat(0), .extent = @splat(1) };
        for (merged[0..rank], 0..) |a, d| {
            s.dims[d] = @intCast(a.dim);
            s.stride[d] = @intCast(a.stride);
            s.before[d] = @intCast(a.before);
            s.extent[d] = @intCast(a.extent);
        }
        return s;
    }

    /// Whether axis `d` reads outside its source run anywhere.
    pub fn padded(self: *const StepView, d: usize) bool {
        return self.before[d] != 0 or self.extent[d] != self.dims[d];
    }

    pub fn elems(self: *const StepView) usize {
        var n: usize = 1;
        for (self.dims[0..self.rank]) |d| n *= d;
        return n;
    }
};

/// An explicit value crossing between placements.  Transfer lowering decides
/// whether this becomes a copy, a unified-memory alias + synchronization, or
/// disappears because both placements are identical.
pub const StepTransfer = struct {
    dst: TensorId,
    src: TensorId,
    source: Placement,
    destination: Placement,
};

pub const Step = union(enum) {
    MatMul: StepMatMul,
    Map: StepMap,
    Softmax: StepSoftmax,
    Conv1D: StepConv1D,
    Conv2D: StepConv2D,
    Pool2D: StepPool2D,
    LayerNorm: StepLayerNorm,
    RMSNorm: StepRMSNorm,
    Attention: StepAttention,
    ArgMax: StepArgMax,
    TopK: StepTopK,
    Scatter: StepScatter,
    Reduce: StepReduce,
    ConcatScalar: StepConcatScalar,
    Copy: StepCopy,

    GatherRows: StepGatherRows,
    Gather: StepGather,
    GatherND: StepGatherND,

    RoPE1D: StepRoPE1D,

    SequenceAppend: StepSequenceAppend,

    If: StepIf,
    Loop: StepLoop,

    RFFT: StepRFFT,
    STFT: StepSTFT,

    ReshapeScalar: StepReshapeScalar,
    View: StepView,

    MatMulNT: StepMatMulNT,
    Transfer: StepTransfer,
};

/// A scheduled operation, the placement at which it executes, and which of its
/// operands the executing backend reads on the host.
///
/// `host_operands` is a bitmask over `tensorUses(&op).slice()`: a set bit means
/// the runtime resolves that operand's value on the CPU while stepping the
/// schedule — control-flow predicates, and nothing else. Such an operand must be
/// CPU-placed; every other operand must match `placement`. The compiler sets the
/// mask from `controlHostOperands` and inserts the transfers that make it true,
/// so a host read can never silently observe a stale device value. Kernels get
/// no say: an operand a backend cannot consume on the device makes the op
/// unsupported there, rather than quietly moving work to the CPU.
///
/// A step whose `placement` is the host inside a device program is the compiler's
/// choice too (`placement.hostLookups`): everything it reads and writes is
/// host-placed, and a `Transfer` carries its result across.
pub const PlacedStep = struct {
    origin: ?@import("../diagnostic.zig").Origin = null,
    placement: Placement = .{},
    host_operands: u64 = 0,
    op: Step,

    pub fn readsOperandOnHost(self: PlacedStep, index: usize) bool {
        return index < 64 and (self.host_operands & (@as(u64, 1) << @intCast(index))) != 0;
    }
};

pub const Access = enum { read, write, read_write };
pub const TensorUse = struct { id: *TensorId, access: Access };

/// Fixed-capacity operand description.  The largest payload is If (predicate
/// plus three lists of 16 tensors).  Capacity matches the `host_operands` mask
/// width so every operand is addressable by it.
pub const TensorUses = struct {
    items: [64]TensorUse = undefined,
    len: usize = 0,

    fn add(self: *TensorUses, id: *TensorId, access: Access) void {
        std.debug.assert(self.len < self.items.len);
        self.items[self.len] = .{ .id = id, .access = access };
        self.len += 1;
    }

    fn addOptional(self: *TensorUses, id: *?TensorId, access: Access) void {
        if (id.* != null) self.add(&id.*.?, access);
    }

    pub fn slice(self: *const TensorUses) []const TensorUse {
        return self.items[0..self.len];
    }
};

/// Complete, explicit operand roles, as pointers into the step so one walk
/// serves reading, placement validation, and operand rewriting.  Deliberately
/// not reflection: TensorId and BlockId are both u32, so field walking cannot
/// tell a storage dependency from a control-flow block id.
pub fn tensorUses(step: *Step) TensorUses {
    var out: TensorUses = .{};
    switch (step.*) {
        .MatMul => |*s| {
            out.add(&s.c, if (s.beta == 0) .write else .read_write);
            out.add(&s.a, .read);
            out.add(&s.b, .read);
        },
        .Map => |*s| {
            out.add(&s.out, .write);
            for (s.in[0..s.op.arity()]) |*id| out.add(id, .read);
        },
        .Softmax => |*s| {
            out.add(&s.out, .write);
            out.add(&s.a, .read);
        },
        .Conv1D => |*s| {
            out.add(&s.out, .write);
            out.add(&s.x, .read);
            out.add(&s.w, .read);
            out.addOptional(&s.bias, .read);
        },
        .Pool2D => |*s| {
            out.add(&s.out, .write);
            out.add(&s.x, .read);
        },
        .Conv2D => |*s| {
            out.add(&s.out, .write);
            out.add(&s.x, .read);
            out.add(&s.w, .read);
            out.addOptional(&s.bias, .read);
        },
        .LayerNorm => |*s| {
            out.add(&s.out, .write);
            out.add(&s.x, .read);
            out.add(&s.gamma, .read);
            out.add(&s.beta, .read);
        },
        .RMSNorm => |*s| {
            out.add(&s.out, .write);
            out.add(&s.x, .read);
            out.add(&s.gamma, .read);
            out.add(&s.beta, .read);
            // Appended last on purpose: `host_operands` is a positional mask, so an
            // optional operand may not shift the index of any operand before it.
            out.addOptional(&s.residual, .read);
        },
        .Attention => |*s| {
            out.add(&s.out, .write);
            out.add(&s.q, .read);
            out.add(&s.k, .read);
            out.add(&s.v, .read);
            out.addOptional(&s.query_positions, .read);
            out.addOptional(&s.kv_lengths, .read);
            out.addOptional(&s.rel, .read);
            out.addOptional(&s.bias, .read);
        },
        .ArgMax => |*s| {
            out.add(&s.out, .write);
            out.add(&s.a, .read);
        },
        .TopK => |*s| {
            out.add(&s.values, .write);
            out.add(&s.indices, .write);
            out.add(&s.a, .read);
        },
        .Scatter => |*s| {
            out.add(&s.data, .read_write);
            out.add(&s.indices, .read);
            out.add(&s.updates, .read);
        },
        .Reduce => |*s| {
            out.add(&s.out, .write);
            out.add(&s.a, .read);
        },
        .ConcatScalar => |*s| {
            out.add(&s.out, .write);
            for (s.inputs[0..s.input_count]) |*id| out.add(id, .read);
        },
        .Copy => |*s| {
            out.add(&s.dst, .write);
            out.add(&s.src, .read);
        },
        .GatherRows => |*s| {
            out.add(&s.out, .write);
            out.add(&s.table, .read);
            out.add(&s.indices, .read);
        },
        .GatherND => |*s| {
            out.add(&s.out, .write);
            out.add(&s.data, .read);
            out.add(&s.indices, .read);
        },
        .Gather => |*s| {
            out.add(&s.out, .write);
            out.add(&s.data, .read);
            out.add(&s.indices, .read);
        },
        .RoPE1D => |*s| {
            out.add(&s.out, .write);
            out.add(&s.x, .read);
            out.add(&s.positions, .read);
        },
        .SequenceAppend => |*s| {
            out.add(&s.cache, .read_write);
            out.add(&s.new_kv, .read);
            out.add(&s.end_index, .read);
        },
        .If => |*s| {
            out.add(&s.cond, .read);
            const n: usize = @intCast(s.output_count);
            for (s.outputs[0..n]) |*id| out.add(id, .write);
            for (s.then_outputs[0..n]) |*id| out.add(id, .read);
            for (s.else_outputs[0..n]) |*id| out.add(id, .read);
        },
        .Loop => |*s| {
            out.addOptional(&s.trip_count, .read);
            out.addOptional(&s.cond, .read);
            const n: usize = @intCast(s.carried_count);
            for (s.carried[0..n]) |*id| out.add(id, .read_write);
            for (s.body_carried_outputs[0..n]) |*id| out.add(id, .read_write);
        },
        .RFFT => |*s| {
            out.add(&s.out, .write);
            out.add(&s.x, .read);
        },
        .STFT => |*s| {
            out.add(&s.out, .write);
            out.add(&s.signal, .read);
            out.add(&s.window, .read);
        },
        .ReshapeScalar => |*s| {
            out.add(&s.dst, .write);
            out.add(&s.src, .read);
        },
        .View => |*s| {
            out.add(&s.dst, .write);
            out.add(&s.src, .read);
        },
        .MatMulNT => |*s| {
            out.add(&s.c, if (s.beta == 0) .write else .read_write);
            out.add(&s.a, .read);
            out.add(&s.b, .read);
        },
        .Transfer => |*s| {
            out.add(&s.dst, .write);
            out.add(&s.src, .read);
        },
    }
    return out;
}

/// Bit for `field` within `uses`, by pointer identity — so a caller names the
/// operand it means instead of tracking its position in the walk.
pub fn operandMask(uses: TensorUses, field: *const TensorId) u64 {
    for (uses.slice(), 0..) |use, i| {
        if (use.id == field) return @as(u64, 1) << @intCast(i);
    }
    return 0;
}

/// Operands the runtime resolves on the CPU regardless of target: control-flow
/// predicates are evaluated by the executor stepping the schedule, never by a
/// kernel. This is the only source of host reads — see `PlacedStep`.
pub fn controlHostOperands(step: *Step) u64 {
    const uses = tensorUses(step);
    return switch (step.*) {
        .If => |*s| operandMask(uses, &s.cond),
        .Loop => |*s| (if (s.trip_count != null) operandMask(uses, &s.trip_count.?) else 0) |
            (if (s.cond != null) operandMask(uses, &s.cond.?) else 0),
        else => 0,
    };
}

pub const TensorPlacement = struct { id: TensorId, placement: Placement };
pub const PlacementError = error{ InvalidProgram, MissingPlacement, PlacementMismatch, MissingTransfer };

/// Validated executable schedule.
///
/// Contract:
/// - Produced by `graph/program.compileGraph` after full graph + storage validation.
/// - Execution must assume correctness and avoid per-step argument checks.
/// - Runtime can still fail due to backend errors (e.g. Unsupported) or storage errors.
pub const Block = struct {
    steps: []PlacedStep,
};

/// One physical allocation shared by non-overlapping logical workspace tensors.
/// Logical layout remains on each TensorId; the storage manager owns the backing
/// through the owner id and resolves every member to it.
pub const WorkspaceSlot = struct {
    owner: TensorId,
    members: []TensorId,
    /// Bytes of the one buffer, host or device: the largest member.
    bytes: usize,
    placement: Placement,
    /// True only when the compiler populated the owner (for example Iota/Dim)
    /// and materialization must preserve those bytes.
    preserve_contents: bool = false,
};

pub const ExecutableProgram = struct {
    allocator: std.mem.Allocator,
    steps: []PlacedStep,
    blocks: []Block = &[_]Block{},
    outputs: []TensorId,
    /// The placement every non-`Transfer` step executes at. Constant for the
    /// program's lifetime, so a backend checks it once instead of walking the
    /// schedule to re-derive what placement already decided.
    target: Placement = .{},
    tensor_placements: []TensorPlacement = &[_]TensorPlacement{},
    /// Storage allocated specifically for this compiled specialization. External
    /// inputs, parameters, and model state are excluded. The owning model uses
    /// this list to reclaim an evicted specialization's workspace.
    owned_tensors: []TensorId = &[_]TensorId{},
    /// Values fixed at compile time (a `Dim`, an `Iota` grid). Read-only, so they
    /// live with the weights and every run of the program shares them; whoever
    /// owns the program releases their bytes with it.
    constant_tensors: []TensorId = &[_]TensorId{},
    workspace_slots: []WorkspaceSlot = &[_]WorkspaceSlot{},
    workspace_bytes: usize = 0,

    const Self = @This();

    /// Placements are sorted by tensor id at compile time, so this is a binary
    /// search rather than the scan a per-operand lookup would otherwise repeat.
    pub fn placementOf(self: *const Self, id: TensorId) ?Placement {
        var lo: usize = 0;
        var hi: usize = self.tensor_placements.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const entry = self.tensor_placements[mid];
            if (entry.id == id) return entry.placement;
            if (entry.id < id) lo = mid + 1 else hi = mid;
        }
        return null;
    }

    /// Validate the placed schedule recursively. Transfer is the only operation
    /// allowed to mention values at two different placements.
    pub fn validatePlacements(self: *const Self) PlacementError!void {
        try self.validateStepList(self.steps);
        for (self.blocks) |block| try self.validateStepList(block.steps);
    }

    fn validateStepList(self: *const Self, steps: []PlacedStep) PlacementError!void {
        for (steps) |*placed| {
            switch (placed.op) {
                .Transfer => |transfer| {
                    if (!placed.placement.eql(transfer.destination)) return error.PlacementMismatch;
                    const src = self.placementOf(transfer.src) orelse return error.MissingPlacement;
                    const dst = self.placementOf(transfer.dst) orelse return error.MissingPlacement;
                    if (!src.eql(transfer.source) or !dst.eql(transfer.destination)) return error.PlacementMismatch;
                },
                else => {
                    const uses = tensorUses(&placed.op);
                    for (uses.slice(), 0..) |use, i| {
                        const actual = self.placementOf(use.id.*) orelse return error.MissingPlacement;
                        if (placed.readsOperandOnHost(i)) {
                            // The value is consumed on the CPU, so it must live
                            // there — either host-owned, or transferred back.
                            if (actual.kind != .cpu) return error.PlacementMismatch;
                        } else if (use.access != .read or placed.placement.kind == .cpu) {
                            // A step writes only where it executes, and one placed
                            // on the host cannot see a device value at all.
                            if (!actual.eql(placed.placement)) return error.MissingTransfer;
                        }
                    }
                },
            }
        }
    }

    pub fn deinit(self: *Self) void {
        self.allocator.free(self.steps);
        for (self.blocks) |block| {
            if (block.steps.len != 0) self.allocator.free(block.steps);
        }
        if (self.blocks.len != 0) self.allocator.free(self.blocks);
        self.allocator.free(self.outputs);
        if (self.tensor_placements.len != 0) self.allocator.free(self.tensor_placements);
        if (self.owned_tensors.len != 0) self.allocator.free(self.owned_tensors);
        if (self.constant_tensors.len != 0) self.allocator.free(self.constant_tensors);
        for (self.workspace_slots) |slot| self.allocator.free(slot.members);
        if (self.workspace_slots.len != 0) self.allocator.free(self.workspace_slots);
        self.* = undefined;
    }
};

test "placement verifier requires a step to write where it executes" {
    const cpu: Placement = .{};
    const gpu: Placement = .{ .kind = .webgpu };
    var steps = [_]PlacedStep{.{
        .placement = gpu,
        // The verifier reads where a step runs and what it touches, not its walk.
        .op = .{ .Map = .{ .op = .{ .unary = .relu }, .out = 2, .in = .{ 1, 0, 0 }, .walk = undefined } },
    }};
    // `a` is read-only and host-owned, which is a legal upload; `out` is written
    // on the GPU and so cannot be CPU-placed.
    var placements = [_]TensorPlacement{
        .{ .id = 1, .placement = cpu },
        .{ .id = 2, .placement = cpu },
    };
    const program: ExecutableProgram = .{
        .allocator = std.testing.allocator,
        .steps = &steps,
        .outputs = @constCast(&[_]TensorId{2}),
        .tensor_placements = &placements,
    };
    try std.testing.expectError(error.MissingTransfer, program.validatePlacements());
}

test "placement verifier accepts an explicit transfer" {
    const cpu: Placement = .{};
    const gpu: Placement = .{ .kind = .webgpu };
    var steps = [_]PlacedStep{.{
        .placement = gpu,
        .op = .{ .Transfer = .{ .dst = 2, .src = 1, .source = cpu, .destination = gpu } },
    }};
    var placements = [_]TensorPlacement{
        .{ .id = 1, .placement = cpu },
        .{ .id = 2, .placement = gpu },
    };
    const program: ExecutableProgram = .{
        .allocator = std.testing.allocator,
        .steps = &steps,
        .outputs = @constCast(&[_]TensorId{2}),
        .tensor_placements = &placements,
    };
    try program.validatePlacements();
}

test "placement verifier forbids GPU executor host-control reads" {
    const gpu: Placement = .{ .kind = .webgpu };
    var steps = [_]PlacedStep{.{
        .placement = gpu,
        .host_operands = 1, // the If predicate is resolved on the CPU
        .op = .{ .If = .{
            .cond = 1,
            .then_block = 0,
            .else_block = 1,
            .output_count = 0,
            .outputs = @splat(0),
            .then_outputs = @splat(0),
            .else_outputs = @splat(0),
        } },
    }};
    var placements = [_]TensorPlacement{.{ .id = 1, .placement = gpu }};
    const program: ExecutableProgram = .{
        .allocator = std.testing.allocator,
        .steps = &steps,
        .outputs = @constCast(&[_]TensorId{}),
        .tensor_placements = &placements,
    };
    try std.testing.expectError(error.PlacementMismatch, program.validatePlacements());
}

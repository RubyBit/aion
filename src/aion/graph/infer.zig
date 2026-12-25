// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
const std = @import("std");

const graph_mod = @import("graph.zig");
const types = @import("../backend/types.zig");
const diagnostic = @import("../diagnostic.zig");
const window = @import("window.zig");
const Dim = graph_mod.Dim;
const Shape = graph_mod.Shape;

pub const Graph = graph_mod.Graph;
pub const Node = graph_mod.Node;
pub const Op = graph_mod.Op;
pub const ValueId = graph_mod.ValueId;

pub const DType = types.DType;
pub const UnaryOp = types.UnaryOp;

pub const InferError = error{
    InvalidGraph,
    Unsupported,
    RankMismatch,
    ShapeMismatch,
    DTypeMismatch,
} || window.Error;

fn isPowerOfTwoUsize(n: usize) bool {
    return n != 0 and (n & (n - 1)) == 0;
}

/// The float dtypes an elementwise/normalizing op can actually run on. These ops
/// are defined by transcendentals or by a mean/variance, so `i32` is not an
/// unimplemented case to fall back on — it has no meaning here, and admitting it
/// only produced graphs that compiled and then failed inside a backend.
fn isScalarFloat(dt: DType) bool {
    return dt == .f32 or dt == .f16;
}

fn require(cond: bool) InferError!void {
    if (!cond) return InferError.InvalidGraph;
}

fn getValue(graph: *const Graph, id: ValueId) InferError!graph_mod.Value {
    const idx: usize = @intCast(id);
    if (idx >= graph.values.items.len) return InferError.InvalidGraph;
    return graph.values.items[idx];
}

/// One axis of a broadcast. At run time a free length may turn out to be 1, so what it
/// meets decides: 1 yields to it, any other fixed length is the result, and the larger
/// of two free lengths is.
fn broadcastAxis(graph: *Graph, a: Dim, b: Dim) InferError!Dim {
    if (a.size != b.size and a.size != 1 and b.size != 1) return InferError.ShapeMismatch;
    if (a.formula == null) return if (a.size == 1) b else a;
    if (b.formula == null) return if (b.size == 1) a else b;
    return graph.dims.max(a, b);
}

/// The right-aligned broadcast of `values`.
fn broadcast(graph: *Graph, values: []const graph_mod.Value) InferError!Shape {
    var out: Shape = .{};
    for (values) |v| out.rank = @max(out.rank, v.shape.len);
    @memset(out.axes[0..out.rank], .fixed(1));
    for (values) |v| {
        for (out.axes[out.rank - v.shape.len .. out.rank], 0..) |*d, i| d.* = try broadcastAxis(graph, d.*, v.dim(i));
    }
    return out;
}

/// An axis two operands must agree on: fixed if either fixes it.
fn agree(a: Dim, b: Dim) InferError!Dim {
    if (a.size != b.size) return InferError.ShapeMismatch;
    return if (b.formula == null) b else a;
}

/// `agree` along every axis.
fn agreeAll(a: graph_mod.Value, b: graph_mod.Value) InferError!Shape {
    if (a.shape.len != b.shape.len) return InferError.ShapeMismatch;
    var out = a.dims();
    for (out.axes[0..out.rank], 0..) |*d, i| d.* = try agree(d.*, b.dim(i));
    return out;
}

/// Record an output's dtype and axes, checking them against any it already has. Every
/// op derives its axes from its inputs' `Dim`s, so a free length stays free without the
/// op having to say so.
fn setInferred(graph: *Graph, id: ValueId, dtype: DType, axes: []const Dim) InferError!void {
    if (id >= graph.values.items.len) return InferError.InvalidGraph;
    const v = &graph.values.items[id];
    if (v.dtype) |dt| if (dt != dtype) return InferError.DTypeMismatch;
    if (v.shape.len == 0) {
        const shape = try graph.arenaAlloc().alloc(usize, axes.len);
        for (axes, shape) |d, *size| size.* = d.size;
        v.shape = shape;
    } else {
        if (v.shape.len != axes.len) return InferError.ShapeMismatch;
        for (axes, v.shape) |d, size| if (d.size != size) return InferError.ShapeMismatch;
    }
    v.dtype = dtype;
    v.formulas = try graph.dupeFormulas(axes);
}

fn elemCount(axes: []const Dim) InferError!usize {
    var n: usize = 1;
    for (axes) |d| n = std.math.mul(usize, n, d.size) catch return InferError.InvalidGraph;
    return n;
}

fn normalizeAxis(axis: i32, rank: usize) InferError!usize {
    if (rank == 0) return InferError.InvalidGraph;
    const r_i32: i32 = @intCast(rank);
    var ax: i32 = axis;
    if (ax < 0) ax += r_i32;
    if (ax < 0 or ax >= r_i32) return InferError.InvalidGraph;
    return @intCast(ax);
}

/// The shape of `Gather(data, indices)`, for `node`'s first two inputs:
/// data[:axis] ++ indices[batch_dims:] ++ data[axis + 1 ..].
fn gathered(graph: *Graph, node: Node, axis_raw: i32, batch_dims: usize) InferError!struct { axis: usize, shape: Shape } {
    const data = try getValue(graph, node.inputs[0]);
    const indices = try getValue(graph, node.inputs[1]);
    try require(indices.dtype != null);
    try require(data.shape.len != 0 and indices.shape.len != 0);
    if (indices.dtype.? != .i32) return InferError.DTypeMismatch;

    const axis = try normalizeAxis(axis_raw, data.shape.len);
    // Batch dims are a shared prefix of both operands, and they bound `axis` from
    // below: gathering along a batched axis has no meaning.
    if (batch_dims > axis or batch_dims > indices.shape.len) return InferError.Unsupported;

    var shape: Shape = .{};
    for (0..axis) |d| try shape.append(if (d < batch_dims) try agree(data.dim(d), indices.dim(d)) else data.dim(d));
    for (batch_dims..indices.shape.len) |d| try shape.append(indices.dim(d));
    for (axis + 1..data.shape.len) |d| try shape.append(data.dim(d));
    return .{ .axis = axis, .shape = shape };
}

/// Whether two shapes are the same once their axes of length one are left out.
fn sameBarUnitAxes(a: []const usize, b: []const Dim) bool {
    var j: usize = 0;
    for (a) |d| {
        if (d == 1) continue;
        while (j < b.len and b[j].size == 1) j += 1;
        if (j == b.len or b[j].size != d) return false;
        j += 1;
    }
    for (b[j..]) |d| if (d.size != 1) return false;
    return true;
}

pub fn infer(graph: *Graph) InferError!void {
    // Ensure declared inputs are valid.
    for (graph.values.items) |v| {
        if (v.shape.len != 0) {
            if (v.shape.len == 0) return InferError.Unsupported;
            for (v.shape) |d| if (d == 0) return InferError.InvalidGraph;
        }
    }

    // Nodes are assumed to be in topological order (builder appends in that order).
    for (graph.nodes.items) |node| {
        try inferNode(graph, node);
    }

    // Outputs must be inferred.
    for (graph.outputs.items) |oid| {
        const v = try getValue(graph, oid);
        try require(v.dtype != null);
        try require(v.shape.len != 0);
    }
}

fn inferRegion(graph: *Graph, region_id: graph_mod.RegionId) InferError!graph_mod.Region {
    const idx: usize = @intCast(region_id);
    if (idx >= graph.regions.items.len) return InferError.InvalidGraph;
    const region: graph_mod.Region = graph.regions.items[idx];
    for (region.nodes) |node| {
        try inferNode(graph, node);
    }
    for (region.outputs) |oid| {
        const v = try getValue(graph, oid);
        try require(v.dtype != null);
        try require(v.shape.len != 0);
    }
    return region;
}

/// Infer dtype + shape for a single node's output(s), reading its already-inferred
/// inputs. Public so the authoring `Builder` can infer each op as it is added
/// (eager, per-op) rather than only in the whole-graph `infer` sweep — the two
/// share this exact rule set. Safe to call repeatedly (`setInferred` validates a
/// pre-set shape rather than overwriting it).
pub fn inferNode(graph: *Graph, node: Node) InferError!void {
    return inferNodeImpl(graph, node) catch |err| {
        diagnostic.current().recordGraph(.validation, graph, node, err);
        return err;
    };
}

fn inferNodeImpl(graph: *Graph, node: Node) InferError!void {
    if (!graph_mod.opInputCountValid(node.op, node.inputs.len)) return InferError.InvalidGraph;

    switch (node.op) {
        .MatMul => |mm| {
            const a = try getValue(graph, node.inputs[0]);
            const b = try getValue(graph, node.inputs[1]);
            try require(a.dtype != null and b.dtype != null);
            try require(a.shape.len >= 2 and b.shape.len >= 2);
            // B may have fewer batch dims than A — a `[K, N]` weight against a
            // `[batch, seq, K]` activation is the common case, and rank-padding it
            // would mean a materializing copy (impossible for a quantized weight)
            // that also costs it its externally-bound status. A may not be the
            // shorter one: its batch dims are the output's.
            if (b.shape.len > a.shape.len) return InferError.RankMismatch;

            const a_dt: DType = a.dtype.?;
            const b_dt: DType = b.dtype.?;

            const rank: usize = a.shape.len;
            // Right-align B against A, so a dim B lacks behaves exactly like one it
            // has as size 1.
            const b_offset: usize = rank - b.shape.len;

            // Batch axes broadcast; the rest is `[M, K] x [K, N]`.
            var out = a.dims();
            for (b_offset..@max(b_offset, rank - 2)) |d| out.axes[d] = try broadcastAxis(graph, a.dim(d), b.dim(d - b_offset));
            out.axes[rank - 1] = b.dim(b.shape.len - 1);

            const k: usize = a.shape[rank - 1];
            const k_b: usize = b.shape[b.shape.len - 2];
            if (k != k_b) return InferError.ShapeMismatch;

            // DType routing (v0 strict):
            // - If B is quant, A must be f32 and output is f32.
            // - If B is f32, A must be f32 and output is f32.
            // - If B is f16, A must be f16 and output is f16 by default.
            //   If the output dtype is pre-constrained to f32, allow f16->f32 promotion.
            const out_dt: DType = if (b_dt.info().is_quantized or b_dt == .f32)
                .f32
            else if (b_dt == .f16)
                (try getValue(graph, node.output)).dtype orelse .f16
            else
                return InferError.Unsupported;
            if (a_dt != (if (b_dt == .f16) DType.f16 else .f32)) return InferError.DTypeMismatch;
            if (out_dt != .f16 and out_dt != .f32) return InferError.DTypeMismatch;
            try setInferred(graph, node.output, out_dt, out.slice());

            _ = mm; // alpha/beta handled in lowering.
        },

        .ElemwiseBinary => |eb| {
            const a = try getValue(graph, node.inputs[0]);
            const b = try getValue(graph, node.inputs[1]);
            try require(a.dtype != null and b.dtype != null);
            try require(a.shape.len != 0 and b.shape.len != 0);
            if (a.dtype.? != b.dtype.?) return InferError.DTypeMismatch;
            if (a.dtype.? != .f32 and a.dtype.? != .f16 and a.dtype.? != .i32) return InferError.Unsupported;

            const out = try broadcast(graph, &.{ a, b });
            const out_dtype: DType = if (eb.op.isComparison()) .i32 else a.dtype.?;
            try setInferred(graph, node.output, out_dtype, out.slice());
        },

        .Where => {
            const cond = try getValue(graph, node.inputs[0]);
            const a = try getValue(graph, node.inputs[1]);
            const b = try getValue(graph, node.inputs[2]);
            try require(cond.dtype != null and a.dtype != null and b.dtype != null);
            try require(cond.shape.len != 0 and a.shape.len != 0 and b.shape.len != 0);
            if (cond.dtype.? != .i32) return InferError.DTypeMismatch;
            if (a.dtype.? != b.dtype.?) return InferError.DTypeMismatch;
            if (a.dtype.? != .f32 and a.dtype.? != .f16 and a.dtype.? != .i32) return InferError.Unsupported;

            const out = try broadcast(graph, &.{ cond, a, b });
            try setInferred(graph, node.output, a.dtype.?, out.slice());
        },

        .Unary => |u| {
            const a = try getValue(graph, node.inputs[0]);
            try require(a.dtype != null and a.shape.len != 0);
            if (!isScalarFloat(a.dtype.?)) return InferError.Unsupported;
            try setInferred(graph, node.output, a.dtype.?, a.dims().slice());

            _ = u.op;
        },

        .Softmax => |sm| {
            const a = try getValue(graph, node.inputs[0]);
            try require(a.dtype != null and a.shape.len != 0);
            if (!isScalarFloat(a.dtype.?)) return InferError.Unsupported;
            _ = try normalizeAxis(sm.axis, a.shape.len);
            try setInferred(graph, node.output, a.dtype.?, a.dims().slice());
        },

        .Conv1D => |cv| {
            const x = try getValue(graph, node.inputs[0]);
            const w = try getValue(graph, node.inputs[1]);
            try require(x.dtype != null and w.dtype != null);
            try require(x.shape.len >= 2 and w.shape.len == 3);

            if (x.dtype.? != .f32 or w.dtype.? != .f32) return InferError.Unsupported;
            if (x.dtype.? != w.dtype.?) return InferError.DTypeMismatch;

            const rank: usize = x.shape.len;
            const l_in: usize = x.shape[rank - 2];
            const c_in: usize = x.shape[rank - 1];

            const k: usize = w.shape[0];
            const c_in_g: usize = w.shape[1];
            const c_out: usize = w.shape[2];

            if (cv.groups == 0) return InferError.InvalidGraph;
            if (c_in % cv.groups != 0) return InferError.ShapeMismatch;
            if (c_out % cv.groups != 0) return InferError.ShapeMismatch;
            if (c_in_g * cv.groups != c_in) return InferError.ShapeMismatch;

            const windows: window.Axis = .{ .kernel = k, .stride = cv.stride, .dilation = cv.dilation, .before = cv.pad_left, .after = cv.pad_right };
            var out = x.dims();
            out.axes[rank - 2] = try windows.count(&graph.dims, x.dim(rank - 2));
            out.axes[rank - 1] = w.dim(2);

            if (cv.pad_mode == .reflect) {
                if (l_in <= 1) return InferError.InvalidGraph;
                if (cv.pad_left >= l_in or cv.pad_right >= l_in) return InferError.InvalidGraph;
            }

            if (node.inputs.len == 3) {
                const b = try getValue(graph, node.inputs[2]);
                try require(b.dtype != null);
                if (b.dtype.? != .f32) return InferError.Unsupported;
                if (b.dtype.? != x.dtype.?) return InferError.DTypeMismatch;
                if (b.shape.len != 1 or b.shape[0] != c_out) return InferError.ShapeMismatch;
            }

            try setInferred(graph, node.output, .f32, out.slice());
        },

        .Pool2D => |opts| {
            const x = try getValue(graph, node.inputs[0]);
            if (x.dtype == null or !isScalarFloat(x.dtype.?)) return InferError.DTypeMismatch;
            const out = try opts.output(&graph.dims, x.dims());
            try setInferred(graph, node.output, x.dtype.?, out.slice());
        },
        .Conv2D => |cv| {
            const x = try getValue(graph, node.inputs[0]);
            const w = try getValue(graph, node.inputs[1]);
            try require(x.dtype != null and w.dtype != null);
            try require(x.shape.len >= 3 and w.shape.len == 4);

            if (x.dtype.? != .f32 or w.dtype.? != .f32) return InferError.Unsupported;
            if (x.dtype.? != w.dtype.?) return InferError.DTypeMismatch;

            const rank: usize = x.shape.len;
            const h_in: usize = x.shape[rank - 3];
            const w_in: usize = x.shape[rank - 2];
            const c_in: usize = x.shape[rank - 1];

            const k_h: usize = w.shape[0];
            const k_w: usize = w.shape[1];
            const c_in_g: usize = w.shape[2];
            const c_out: usize = w.shape[3];

            if (cv.groups == 0) return InferError.InvalidGraph;
            if (c_in % cv.groups != 0) return InferError.ShapeMismatch;
            if (c_out % cv.groups != 0) return InferError.ShapeMismatch;
            if (c_in_g * cv.groups != c_in) return InferError.ShapeMismatch;

            const windows_h: window.Axis = .{ .kernel = k_h, .stride = cv.stride_h, .dilation = cv.dilation_h, .before = cv.pad_top, .after = cv.pad_bottom };
            const windows_w: window.Axis = .{ .kernel = k_w, .stride = cv.stride_w, .dilation = cv.dilation_w, .before = cv.pad_left, .after = cv.pad_right };
            var out = x.dims();
            out.axes[rank - 3] = try windows_h.count(&graph.dims, x.dim(rank - 3));
            out.axes[rank - 2] = try windows_w.count(&graph.dims, x.dim(rank - 2));
            out.axes[rank - 1] = w.dim(3);

            if (cv.pad_mode == .reflect) {
                if (h_in <= 1 or w_in <= 1) return InferError.InvalidGraph;
                if (cv.pad_top >= h_in or cv.pad_bottom >= h_in) return InferError.InvalidGraph;
                if (cv.pad_left >= w_in or cv.pad_right >= w_in) return InferError.InvalidGraph;
            }

            if (node.inputs.len == 3) {
                const b = try getValue(graph, node.inputs[2]);
                try require(b.dtype != null);
                if (b.dtype.? != .f32) return InferError.Unsupported;
                if (b.dtype.? != x.dtype.?) return InferError.DTypeMismatch;
                if (b.shape.len != 1 or b.shape[0] != c_out) return InferError.ShapeMismatch;
            }

            try setInferred(graph, node.output, .f32, out.slice());
        },

        inline .LayerNorm, .RMSNorm => |ln| {
            const x = try getValue(graph, node.inputs[0]);
            const gamma = try getValue(graph, node.inputs[1]);
            const beta = try getValue(graph, node.inputs[2]);

            try require(x.dtype != null and gamma.dtype != null and beta.dtype != null);
            try require(x.shape.len != 0);
            try require(gamma.shape.len != 0 and beta.shape.len != 0);

            if (x.dtype.? != gamma.dtype.? or x.dtype.? != beta.dtype.?) return InferError.DTypeMismatch;
            if (!isScalarFloat(x.dtype.?)) return InferError.Unsupported;

            if (ln.normalized_shape.len == 0) return InferError.InvalidGraph;
            if (gamma.shape.len != ln.normalized_shape.len or beta.shape.len != ln.normalized_shape.len) return InferError.ShapeMismatch;
            if (x.shape.len < ln.normalized_shape.len) return InferError.RankMismatch;

            // normalized_shape must match trailing dims of x and gamma/beta shapes.
            const norm_len: usize = ln.normalized_shape.len;
            var d: usize = 0;
            while (d < norm_len) : (d += 1) {
                const x_dim: usize = x.shape[x.shape.len - norm_len + d];
                if (x_dim != ln.normalized_shape[d]) return InferError.ShapeMismatch;
                if (gamma.shape[d] != ln.normalized_shape[d] or beta.shape[d] != ln.normalized_shape[d]) return InferError.ShapeMismatch;
            }
            try setInferred(graph, node.output, x.dtype.?, x.dims().slice());
        },

        .Attention => |attn| {
            const q = try getValue(graph, node.inputs[0]);
            const k = try getValue(graph, node.inputs[1]);
            const v = try getValue(graph, node.inputs[2]);
            var control_idx: usize = 3;
            const query_positions = if (attn.has_query_positions) blk: {
                defer control_idx += 1;
                break :blk try getValue(graph, node.inputs[control_idx]);
            } else null;
            const kv_lengths = if (attn.has_kv_lengths) blk: {
                defer control_idx += 1;
                break :blk try getValue(graph, node.inputs[control_idx]);
            } else null;
            const rel = if (attn.has_rel) blk: {
                defer control_idx += 1;
                break :blk try getValue(graph, node.inputs[control_idx]);
            } else null;
            const bias = if (attn.has_bias) try getValue(graph, node.inputs[control_idx]) else null;

            try require(q.dtype != null and k.dtype != null and v.dtype != null);

            // q:[B,L_q,H_q,D_k], k:[B,T,H_kv,D_k], v:[B,T,H_kv,D_v]
            // query_positions:[B,L_q], kv_lengths:[B]
            try require(q.shape.len == 4 and k.shape.len == 4 and v.shape.len == 4);
            if (query_positions) |p| {
                try require(p.dtype != null and p.shape.len == 2);
            }
            if (kv_lengths) |lens| try require(lens.dtype != null and lens.shape.len == 1);

            if (q.dtype.?.info().is_quantized or k.dtype.?.info().is_quantized or v.dtype.?.info().is_quantized) {
                return InferError.Unsupported;
            }

            // Mixed scalar dtypes are accepted for q/k/v (an f16 cache against an
            // f32 q); the kernel accumulates in f32 and emits f32.
            if (q.dtype.? != .f16 and q.dtype.? != .f32) return InferError.Unsupported;
            if (k.dtype.? != .f16 and k.dtype.? != .f32) return InferError.Unsupported;
            if (v.dtype.? != .f16 and v.dtype.? != .f32) return InferError.Unsupported;

            if (query_positions) |p| if (p.dtype.? != .i32) return InferError.DTypeMismatch;
            if (kv_lengths) |lens| if (lens.dtype.? != .i32) return InferError.DTypeMismatch;

            const bsz: usize = q.shape[0];
            const l_q: usize = q.shape[1];
            const h_q: usize = q.shape[2];
            const d_k: usize = q.shape[3];

            const k_b: usize = k.shape[0];
            const t_k: usize = k.shape[1];
            const h_kv: usize = k.shape[2];
            const d_k_cache: usize = k.shape[3];

            const v_b: usize = v.shape[0];
            const t_v: usize = v.shape[1];
            const v_h_kv: usize = v.shape[2];

            if (k_b != bsz or v_b != bsz) return InferError.ShapeMismatch;
            if (h_kv == 0 or h_q == 0) return InferError.ShapeMismatch;
            if (v_h_kv != h_kv) return InferError.ShapeMismatch;
            if (h_q % h_kv != 0) return InferError.ShapeMismatch;
            if (d_k_cache != d_k) return InferError.ShapeMismatch;
            if (t_k != t_v) return InferError.ShapeMismatch;

            if (query_positions) |p| {
                if (p.shape[0] != bsz or p.shape[1] != l_q) return InferError.ShapeMismatch;
            }
            if (kv_lengths) |lens| if (lens.shape[0] != bsz) return InferError.ShapeMismatch;

            if (!(attn.scale > 0.0) or !std.math.isFinite(attn.scale)) return InferError.InvalidGraph;
            if (!std.math.isFinite(attn.attn_logits_soft_cap) or attn.attn_logits_soft_cap < 0.0) return InferError.InvalidGraph;
            // Without positions the queries are the last L_q keys.
            if (query_positions == null and l_q > t_k) return InferError.ShapeMismatch;
            if (rel) |r| {
                try require(r.dtype != null and r.shape.len == 4);
                if (r.dtype.? != .f32) return InferError.DTypeMismatch;
                if (r.shape[0] != bsz or r.shape[1] != h_q or r.shape[2] != l_q) return InferError.ShapeMismatch;
                if (r.shape[3] == 0 or attn.rel_zero_index >= r.shape[3]) return InferError.ShapeMismatch;
            }
            if (bias) |m| {
                try require(m.dtype != null and m.shape.len == 4);
                if (m.dtype.? != .f32) return InferError.DTypeMismatch;
                if (m.shape[0] != 1 and m.shape[0] != bsz) return InferError.ShapeMismatch;
                if (m.shape[1] != 1 and m.shape[1] != h_q) return InferError.ShapeMismatch;
                if (m.shape[2] != l_q or m.shape[3] != t_k) return InferError.ShapeMismatch;
            }

            var out = q.dims();
            out.axes[3] = v.dim(3);
            try setInferred(graph, node.output, .f32, out.slice());
        },

        .Reduce => |rr| {
            const a = try getValue(graph, node.inputs[0]);
            try require(a.dtype != null and a.shape.len != 0);
            if (a.dtype.?.info().is_quantized) return InferError.Unsupported;
            if (a.dtype.? == .i32 and rr.op == .mean) return InferError.Unsupported;

            var out: Shape = .{};
            if (rr.axis) |axis| {
                out = a.dims();
                out.remove(try normalizeAxis(axis, out.rank));
            } else {
                try out.append(.fixed(1));
            }
            try setInferred(graph, node.output, a.dtype.?, out.slice());
        },

        .Concat => |cc| {
            const first = try getValue(graph, node.inputs[0]);
            try require(first.dtype != null and first.shape.len != 0);
            if (first.dtype.?.info().is_quantized) return InferError.Unsupported;

            const rank: usize = first.shape.len;
            const axis: usize = try normalizeAxis(cc.axis, rank);

            var out = first.dims();
            for (node.inputs[1..]) |id| {
                const v = try getValue(graph, id);
                try require(v.dtype != null and v.shape.len != 0);
                if (v.dtype.? != first.dtype.?) return InferError.DTypeMismatch;
                if (v.shape.len != rank) return InferError.RankMismatch;
                for (out.axes[0..rank], 0..) |*d, i| {
                    d.* = if (i == axis) try graph.dims.add(d.*, v.dim(i)) else try agree(d.*, v.dim(i));
                }
            }
            try setInferred(graph, node.output, first.dtype.?, out.slice());
        },

        .RFFT => {
            const x = try getValue(graph, node.inputs[0]);
            try require(x.dtype != null and x.shape.len != 0);

            // v0: f32 only.
            if (x.dtype.? != .f32) return InferError.Unsupported;

            const n_fft: usize = x.shape[x.shape.len - 1];
            if (!isPowerOfTwoUsize(n_fft) or n_fft < 4) return InferError.ShapeMismatch;

            // One-sided bins = n_fft/2 + 1; packed real+imag = n_fft + 2.
            var out = x.dims();
            const bins = &out.axes[out.rank - 1];
            bins.* = try graph.dims.add(bins.*, .fixed(2));
            try setInferred(graph, node.output, .f32, out.slice());
        },

        .STFT => |st| {
            const signal = try getValue(graph, node.inputs[0]);
            const taper = try getValue(graph, node.inputs[1]);
            try require(signal.dtype != null and taper.dtype != null);

            // v0: f32 only.
            if (signal.dtype.? != .f32 or taper.dtype.? != .f32) return InferError.Unsupported;

            if (signal.shape.len != 2) return InferError.RankMismatch;
            if (taper.shape.len != 1) return InferError.RankMismatch;

            const n_fft: usize = st.n_fft;
            const hop: usize = st.hop_length;
            if (!isPowerOfTwoUsize(n_fft) or n_fft < 4) return InferError.ShapeMismatch;
            if (hop == 0) return InferError.InvalidGraph;
            if (taper.shape[0] != n_fft) return InferError.ShapeMismatch;

            // Centring pads half a frame on each side.
            const pad = if (st.center) n_fft / 2 else 0;
            const frames: window.Axis = .{ .kernel = n_fft, .stride = hop, .before = pad, .after = pad };
            try setInferred(graph, node.output, .f32, &.{
                signal.dim(0),
                try frames.count(&graph.dims, signal.dim(1)),
                .fixed(n_fft + 2),
            });
        },

        .Copy => {
            const a = try getValue(graph, node.inputs[0]);
            try require(a.dtype != null and a.shape.len != 0);
            try setInferred(graph, node.output, a.dtype.?, a.dims().slice());
        },

        .ViewReshape => |vr| {
            const a = try getValue(graph, node.inputs[0]);
            try require(a.dtype != null and a.shape.len != 0);

            if (vr.new_shape.len == 0) return InferError.Unsupported;
            if (try elemCount(a.dims().slice()) != try elemCount(vr.new_shape)) return InferError.ShapeMismatch;
            try setInferred(graph, node.output, a.dtype.?, vr.new_shape);
        },

        .ViewSqueeze => |vs| {
            const a = try getValue(graph, node.inputs[0]);
            try require(a.dtype != null and a.shape.len != 0);

            var out = a.dims();
            const axis = try normalizeAxis(vs.axis, out.rank);
            if (a.shape[axis] != 1) return InferError.ShapeMismatch;
            out.remove(axis);
            try setInferred(graph, node.output, a.dtype.?, out.slice());
        },

        .ViewUnsqueeze => |vu| {
            const a = try getValue(graph, node.inputs[0]);
            try require(a.dtype != null and a.shape.len != 0);

            var out = a.dims();
            try out.insert(try normalizeAxis(vu.axis, out.rank + 1), .fixed(1));
            try setInferred(graph, node.output, a.dtype.?, out.slice());
        },

        .ViewPermute => |pm| {
            const a = try getValue(graph, node.inputs[0]);
            try require(a.dtype != null);
            if (pm.perm.len != a.shape.len) return InferError.ShapeMismatch;
            var out: Shape = .{};
            for (pm.perm, 0..) |p, i| {
                if (p >= a.shape.len or std.mem.indexOfScalar(usize, pm.perm[0..i], p) != null) return InferError.InvalidGraph;
                try out.append(a.dim(p));
            }
            try setInferred(graph, node.output, a.dtype.?, out.slice());
        },

        .Pad => |pd| {
            const a = try getValue(graph, node.inputs[0]);
            try require(a.dtype != null);
            if (pd.before.len != a.shape.len or pd.after.len != a.shape.len) return InferError.ShapeMismatch;
            var out = a.dims();
            for (out.axes[0..out.rank], pd.before, pd.after) |*d, before, after| {
                // A reflection mirrors the axis once, so it needs more than it adds.
                if (pd.mode == .reflect and @max(before, after) >= d.size) return InferError.ShapeMismatch;
                d.* = try graph.dims.add(d.*, .fixed(before +| after));
            }
            try setInferred(graph, node.output, a.dtype.?, out.slice());
        },

        .ViewSliceND => |sl| {
            const a = try getValue(graph, node.inputs[0]);
            try require(a.dtype != null and a.shape.len != 0);

            if (sl.starts.len != a.shape.len or sl.lens.len != a.shape.len) return InferError.ShapeMismatch;
            for (sl.starts, sl.lens, a.shape) |start, len, size| {
                if (len.size == 0 or start.size +| len.size > size) return InferError.ShapeMismatch;
            }
            try setInferred(graph, node.output, a.dtype.?, sl.lens);
        },

        .Gather => |gg| {
            const data = try getValue(graph, node.inputs[0]);
            try require(data.dtype != null);
            const picked = try gathered(graph, node, gg.axis, gg.batch_dims);
            const out_dtype: DType = switch (data.dtype.?) {
                .f16, .f32, .i32 => data.dtype.?,
                .q8_0 => blk: {
                    // Only the specialized embedding step reads a quantized table.
                    const indices = try getValue(graph, node.inputs[1]);
                    if (picked.axis != 0 or data.shape.len != 2 or indices.shape.len != 2) return InferError.Unsupported;
                    break :blk .f32;
                },
                else => return InferError.Unsupported,
            };

            try setInferred(graph, node.output, out_dtype, picked.shape.slice());
        },

        .Dim => |dd| {
            const input = try getValue(graph, node.inputs[0]);
            try require(input.dtype != null and input.shape.len != 0);
            _ = try normalizeAxis(dd.axis, input.shape.len);
            try setInferred(graph, node.output, .i32, &.{.fixed(1)});
        },

        .TopK => |tk| {
            const x = try getValue(graph, node.inputs[0]);
            try require(x.dtype != null and x.shape.len >= 1);
            // Float only, matching ArgMax: an integer top-k is meaningful but no
            // backend implements one, and admitting it defers the failure to exec.
            if (!isScalarFloat(x.dtype.?)) return InferError.Unsupported;
            const rank: usize = x.shape.len;
            const axis: usize = try normalizeAxis(tk.axis, rank);
            if (tk.k == 0 or tk.k > x.shape[axis]) return InferError.InvalidGraph;
            if (node.extra_outputs.len != 1) return InferError.InvalidGraph;

            var out = x.dims();
            out.axes[axis] = .fixed(tk.k);
            try setInferred(graph, node.output, x.dtype.?, out.slice());
            try setInferred(graph, node.extra_outputs[0], .i32, out.slice());
        },

        .Iota => |io| {
            const input = try getValue(graph, node.inputs[0]);
            try require(input.dtype != null and input.shape.len != 0);
            _ = try normalizeAxis(io.axis, input.shape.len);
            try setInferred(graph, node.output, .i32, input.dims().slice());
        },

        .RoPE1D => |rp| {
            const x = try getValue(graph, node.inputs[0]);
            const positions = try getValue(graph, node.inputs[1]);

            try require(x.dtype != null and positions.dtype != null);
            try require(x.shape.len == 4);
            try require(positions.shape.len == 2);

            if (x.dtype.? != .f16 and x.dtype.? != .f32) return InferError.Unsupported;
            if (positions.dtype.? != .i32) return InferError.DTypeMismatch;

            if (positions.shape[0] != x.shape[0] or positions.shape[1] != x.shape[1]) return InferError.ShapeMismatch;

            if (!(rp.base_frequency > 0.0) or !std.math.isFinite(rp.base_frequency)) return InferError.InvalidGraph;
            if (!(rp.scale_factor > 0.0) or !std.math.isFinite(rp.scale_factor)) return InferError.InvalidGraph;
            if (!std.math.isFinite(rp.rope_proportion)) return InferError.InvalidGraph;
            if (rp.rope_proportion < 0.0 or rp.rope_proportion > 1.0) return InferError.InvalidGraph;

            try setInferred(graph, node.output, x.dtype.?, x.dims().slice());
        },

        .Cast => |ct| {
            const x = try getValue(graph, node.inputs[0]);
            try require(x.dtype != null);
            if (x.dtype.?.info().is_quantized) return InferError.Unsupported;
            if (ct.to_dtype.info().is_quantized) return InferError.Unsupported;
            // Any pair of f32, f16 and i32.
            const scalar = [_]DType{ .f32, .f16, .i32 };
            if (std.mem.indexOfScalar(DType, &scalar, x.dtype.?) == null or
                std.mem.indexOfScalar(DType, &scalar, ct.to_dtype) == null) return InferError.Unsupported;
            try setInferred(graph, node.output, ct.to_dtype, x.dims().slice());
        },

        .If => |iff| {
            const cond = try getValue(graph, node.inputs[0]);
            try require(cond.dtype != null and cond.shape.len != 0);
            if (cond.dtype.? != .i32 or cond.shape.len != 1 or cond.shape[0] != 1) return InferError.DTypeMismatch;

            const then_region: graph_mod.Region = try inferRegion(graph, iff.then_region);
            const else_region: graph_mod.Region = try inferRegion(graph, iff.else_region);
            if (then_region.outputs.len != 1 or else_region.outputs.len != 1) return InferError.InvalidGraph;
            const then_v = try getValue(graph, then_region.outputs[0]);
            const else_v = try getValue(graph, else_region.outputs[0]);
            try require(then_v.dtype != null and else_v.dtype != null);
            if (then_v.dtype.? != else_v.dtype.?) return InferError.DTypeMismatch;
            const out = try agreeAll(then_v, else_v);
            try setInferred(graph, node.output, then_v.dtype.?, out.slice());
        },

        .Loop => |lp| {
            if (lp.static_max_trip_count == 0) return InferError.InvalidGraph;
            const n = node.inputs.len;
            if (n == 0 or node.extra_outputs.len + 1 != n) return InferError.InvalidGraph;
            const body_region: graph_mod.Region = try inferRegion(graph, lp.body_region);
            if (body_region.outputs.len != n) return InferError.InvalidGraph;
            var i: usize = 0;
            while (i < n) : (i += 1) {
                const init_v = try getValue(graph, node.inputs[i]);
                try require(init_v.dtype != null and init_v.shape.len != 0);
                const body_v = try getValue(graph, body_region.outputs[i]);
                try require(body_v.dtype != null and body_v.shape.len != 0);
                if (body_v.dtype.? != init_v.dtype.?) return InferError.DTypeMismatch;
                const out = try agreeAll(init_v, body_v);
                const out_id = if (i == 0) node.output else node.extra_outputs[i - 1];
                try setInferred(graph, out_id, init_v.dtype.?, out.slice());
            }
            if (lp.cond_carry) |ci| {
                if (ci >= n) return InferError.InvalidGraph;
                const cv = try getValue(graph, node.inputs[ci]);
                if (cv.dtype.? != .i32 or cv.shape.len != 1 or cv.shape[0] != 1) return InferError.DTypeMismatch;
            }
        },

        .SequenceAppend => {
            const cache = try getValue(graph, node.inputs[0]);
            const new_kv = try getValue(graph, node.inputs[1]);
            const end_index = try getValue(graph, node.inputs[2]);

            try require(cache.dtype != null and new_kv.dtype != null and end_index.dtype != null);
            try require(cache.shape.len == 4 and new_kv.shape.len == 4 and end_index.shape.len == 1);

            if (cache.dtype.? != new_kv.dtype.?) return InferError.DTypeMismatch;
            if (cache.dtype.? != .f32 and cache.dtype.? != .f16) return InferError.Unsupported;
            if (end_index.dtype.? != .i32) return InferError.DTypeMismatch;

            if (cache.shape[0] != new_kv.shape[0]) return InferError.ShapeMismatch;
            if (cache.shape[2] != new_kv.shape[2]) return InferError.ShapeMismatch;
            if (cache.shape[3] != new_kv.shape[3]) return InferError.ShapeMismatch;
            if (end_index.shape[0] != cache.shape[0]) return InferError.ShapeMismatch;

            // In-place append semantics: output aliases cache shape/dtype.
            try setInferred(graph, node.output, cache.dtype.?, cache.dims().slice());
        },

        .ArgMax => |am| {
            const x = try getValue(graph, node.inputs[0]);
            try require(x.dtype != null and x.shape.len >= 1);
            // f32/f16 only: an i32 argmax is meaningful but no backend implements it,
            // and admitting it here just defers the failure to execute time.
            if (!isScalarFloat(x.dtype.?)) return InferError.Unsupported;
            var out = x.dims();
            out.remove(try normalizeAxis(am.axis, out.rank));
            try setInferred(graph, node.output, .i32, out.slice());
        },

        .Scatter => |sc| {
            const data = try getValue(graph, node.inputs[0]);
            const updates = try getValue(graph, node.inputs[2]);
            try require(data.dtype != null and updates.dtype != null);
            switch (data.dtype.?) {
                .f16, .f32, .i32 => {},
                else => return InferError.Unsupported,
            }
            if (updates.dtype.? != data.dtype.?) return InferError.DTypeMismatch;
            const picked = try gathered(graph, node, sc.axis, sc.batch_dims);
            if (!sameBarUnitAxes(updates.shape, picked.shape.slice())) return InferError.ShapeMismatch;
            try setInferred(graph, node.output, data.dtype.?, data.dims().slice());
        },
    }
}

// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

use super::{Layer, Linear, field, named, scoped};
use crate::graph::{self, Builder, Dim, Role, Value, Weight, Window};
use crate::{DType, Error};

/// Independent 1-D RoPE per spatial axis, over consecutive slices of the head:
/// a 2-D patch rotates its first half by its x position and its second by its
/// y. The head splits evenly across the position tensors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AxialRope {
    pub base_frequency: f32,
}

impl Default for AxialRope {
    fn default() -> AxialRope {
        AxialRope { base_frequency: 10000.0 }
    }
}

impl AxialRope {
    pub fn forward<'b>(&self, x: Value<'b>, positions: &[Value<'b>]) -> Value<'b> {
        let b = x.builder();
        let Ok(shape) = x.shape() else { return b.dead() };
        let head_dim = shape.last().copied().unwrap_or(0);
        if positions.is_empty() || head_dim % positions.len() != 0 {
            b.fail(Error::invalid(
                "nn::AxialRope",
                format!("head_dim {head_dim} does not split evenly across {} position tensors", positions.len()),
            ));
            return b.dead();
        }
        let width = head_dim / positions.len();
        let rope = graph::Rope::new(self.base_frequency);
        let parts: Vec<Value<'b>> =
            positions.iter().enumerate().map(|(i, &pos)| x.slice_last(i * width, width).rope(pos, rope)).collect();
        b.concat(&parts, -1)
    }
}

/// A [`KvCache`]'s storage and size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvCacheOptions {
    /// What the cache stores; K and V are cast to it as they are appended.
    pub dtype: DType,
    /// The time axis's size: fixed, or the size this graph is built at when
    /// `capacity_symbol` names a dim symbol a load sizes.
    pub capacity: usize,
    pub capacity_symbol: Option<String>,
    /// May grow when a run needs more room.
    pub growable: bool,
    /// How many earlier positions must stay readable; 0 keeps all of them.
    pub retained_history_tokens: u32,
}

impl KvCacheOptions {
    /// `capacity` entries of f16.
    pub fn fixed(capacity: usize) -> KvCacheOptions {
        KvCacheOptions {
            dtype: DType::F16,
            capacity,
            capacity_symbol: None,
            growable: false,
            retained_history_tokens: 0,
        }
    }

    /// f16, sized at load by the dim symbol `symbol`.
    pub fn sized_by(symbol: impl Into<String>) -> KvCacheOptions {
        KvCacheOptions { capacity: 1, capacity_symbol: Some(symbol.into()), ..KvCacheOptions::fixed(1) }
    }
}

/// A `[batch, capacity, kv_heads, head_dim]` cache the runtime carries across
/// runs: its input, the appends that write each step's K or V into it, and the
/// role and write-back that make it persist ([`declare`](KvCache::declare)).
/// Not a layer: it is graph inputs and outputs, not weights.
#[derive(Debug, Clone)]
pub struct KvCache<'b> {
    /// The cache as the run starts.
    pub input: Value<'b>,
    /// The cache after the appends so far.
    pub current: Value<'b>,
    opts: KvCacheOptions,
}

impl<'b> KvCache<'b> {
    pub fn new(
        b: &'b Builder,
        name: &str,
        batch: usize,
        kv_heads: usize,
        head_dim: usize,
        opts: KvCacheOptions,
    ) -> KvCache<'b> {
        let mut input = b.input(name, opts.dtype, &[batch, opts.capacity, kv_heads, head_dim]);
        if let Some(symbol) = &opts.capacity_symbol {
            input = input.dynamic(1, symbol);
        }
        KvCache { input, current: input, opts }
    }

    /// Write this step's K or V, `[batch, new, kv_heads, head_dim]`, at
    /// `write_index` (i32 `[batch]`), cast to the cache's dtype. Appends chain.
    pub fn append(&mut self, kv: Value<'b>, write_index: Value<'b>) -> Value<'b> {
        let kv = if kv.dtype().ok() == Some(self.opts.dtype) { kv } else { kv.cast(self.opts.dtype) };
        self.current = self.current.sequence_append(kv, write_index);
        self.current
    }

    /// Give the cache its role and make `current` the output `output`, written
    /// back into the cache after each run.
    pub fn declare(&self, output: &str) {
        let b = self.input.builder();
        b.role(
            self.input,
            Role::SequenceCache {
                axis: 1,
                capacity: self.opts.capacity_symbol.as_deref(),
                growable: self.opts.growable,
                retained_history_tokens: self.opts.retained_history_tokens,
            },
        );
        b.state_output(output, self.current, self.input);
    }
}

/// Grouped-query attention, over a KV cache (decode) or a plain sequence
/// (prefill, encoders). Q, K and V are separate projections, the way
/// checkpoints ship them; grouped-query attention is `kv_heads < heads`.
///
/// Without `k_proj` and `v_proj` the layer only reads a cache another layer
/// writes (Gemma shares one cache across a run of layers):
/// [`project`](Attention::project) then gives no K or V.
#[derive(Debug, Clone)]
pub struct Attention {
    pub q_proj: Linear,
    pub k_proj: Option<Linear>,
    pub v_proj: Option<Linear>,
    pub o_proj: Linear,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Applied to the logits; usually `1 / sqrt(head_dim)`.
    pub scale: f32,
    pub window: Window,
    /// Caps logits at `cap * tanh(logit / cap)`; 0 leaves them alone.
    pub logit_soft_cap: f32,
    pub name: Option<String>,
}

impl Attention {
    /// Causal attention that reads a cache: give it K and V projections with
    /// [`with_kv`](Attention::with_kv) to write one.
    pub fn new(
        q_proj: Linear,
        o_proj: Linear,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Attention {
        Attention {
            q_proj,
            k_proj: None,
            v_proj: None,
            o_proj,
            heads,
            kv_heads,
            head_dim,
            scale,
            window: Window::CAUSAL,
            logit_soft_cap: 0.0,
            name: None,
        }
    }

    pub fn with_kv(mut self, k_proj: Linear, v_proj: Linear) -> Attention {
        self.k_proj = Some(k_proj);
        self.v_proj = Some(v_proj);
        self
    }

    pub fn window(mut self, window: Window) -> Attention {
        self.window = window;
        self
    }

    pub fn logit_soft_cap(mut self, cap: f32) -> Attention {
        self.logit_soft_cap = cap;
        self
    }

    fn check(&self, b: &Builder) -> bool {
        let problem = if self.heads == 0 || self.kv_heads == 0 || self.head_dim == 0 {
            Some("heads, kv_heads and head_dim must be more than 0".to_owned())
        } else if self.heads % self.kv_heads != 0 {
            Some(format!("heads ({}) must be a multiple of kv_heads ({})", self.heads, self.kv_heads))
        } else if self.k_proj.is_some() != self.v_proj.is_some() {
            Some("give both k_proj and v_proj, or neither".to_owned())
        } else {
            None
        };
        if let Some(p) = problem {
            b.fail(Error::invalid("nn::Attention", p));
        }
        !b.failed()
    }

    /// Q, K and V, projected and split into heads, `[batch, seq, heads,
    /// head_dim]` (K and V with `kv_heads`): the layout Q/K norms and RoPE work
    /// in, and the cache's. K and V are `None` without their projections.
    pub fn project<'b>(&self, x: Value<'b>) -> (Value<'b>, Option<Value<'b>>, Option<Value<'b>>) {
        let b = x.builder();
        if !self.check(b) {
            return (b.dead(), None, None);
        }
        scoped(b, self.name.as_deref(), || {
            let q = field(b, self.q_proj.name(), "q_proj", || self.q_proj.forward(x));
            let k = self.k_proj.as_ref().map(|p| field(b, p.name(), "k_proj", || p.forward(x)));
            let v = self.v_proj.as_ref().map(|p| field(b, p.name(), "v_proj", || p.forward(x)));
            // As authored, so a batch or time axis the caller left free stays
            // free through the reshape.
            let Ok(dims) = q.dims() else { return (b.dead(), None, None) };
            let batch = dims.first().cloned().unwrap_or(Dim::Fixed(1));
            let seq = if dims.len() >= 3 { dims[1].clone() } else { Dim::Fixed(1) };
            let heads = |n: usize| [batch.clone(), seq.clone(), Dim::Fixed(n), Dim::Fixed(self.head_dim)];
            (
                q.reshape(heads(self.heads)),
                k.map(|k| k.reshape(heads(self.kv_heads))),
                v.map(|v| v.reshape(heads(self.kv_heads))),
            )
        })
    }

    /// Attend `q` over `k` and `v`, `[batch, t, kv_heads, head_dim]`, then
    /// project out. `query_positions` (i32 `[batch, query]`) defaults to each
    /// query's row, and `kv_lengths` (i32 `[batch]`) to all of `t`, so causal
    /// attention with fewer queries than keys needs the positions.
    pub fn attend<'b>(
        &self,
        q: Value<'b>,
        k: Value<'b>,
        v: Value<'b>,
        query_positions: Option<Value<'b>>,
        kv_lengths: Option<Value<'b>>,
    ) -> Value<'b> {
        let b = q.builder();
        if !self.check(b) {
            return b.dead();
        }
        scoped(b, self.name.as_deref(), || {
            let opts = graph::Attention {
                window: self.window,
                logit_soft_cap: self.logit_soft_cap,
                query_positions,
                kv_lengths,
                ..graph::Attention::new(self.scale)
            };
            let attn = q.attention(k, v, opts);
            let (Ok(dims), Ok(shape)) = (attn.dims(), attn.shape()) else { return b.dead() };
            let [d0, d1, ..] = &dims[..] else { return b.dead() };
            let [_, _, heads, head_dim] = shape[..] else { return b.dead() };
            let merged = attn.reshape([d0.clone(), d1.clone(), Dim::Fixed(heads * head_dim)]);
            field(b, self.o_proj.name(), "o_proj", || self.o_proj.forward(merged))
        })
    }
}

/// Relative-position multi-head self-attention (Transformer-XL, Conformer).
///
/// A score is `((q + u)·k_j + (q + v)·pos[zero + j - i]) * scale`: the content
/// term is ordinary attention of `q + u`, the position term one matmul against
/// the table, which [`Value::attention`] adds as its `rel` input.
///
/// `pos_emb` is the projected table laid out as that matmul reads it,
/// `[heads, head_dim, P]`, and `pos_bias_u`, `pos_bias_v` the optional
/// `[heads, head_dim]` learned biases; the head count and width are read off
/// `pos_emb`, so nothing can disagree with it. A mask `[query, key]`, for what a
/// window cannot say (streaming padding), is given per call.
#[derive(Debug, Clone)]
pub struct RelPosSelfAttention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub pos_emb: Weight,
    pub pos_bias_u: Option<Weight>,
    pub pos_bias_v: Option<Weight>,
    pub scale: f32,
    /// Keys outside it are skipped, not masked.
    pub window: Window,
    /// `pos_emb`'s row for distance zero; `None` is its middle row.
    pub relative_zero_index: Option<usize>,
    pub logit_soft_cap: f32,
    pub name: Option<String>,
}

impl RelPosSelfAttention {
    /// Full attention without position biases, scaled by `scale`.
    pub fn new(
        q_proj: Linear,
        k_proj: Linear,
        v_proj: Linear,
        o_proj: Linear,
        pos_emb: Weight,
        scale: f32,
    ) -> RelPosSelfAttention {
        RelPosSelfAttention {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            pos_emb,
            pos_bias_u: None,
            pos_bias_v: None,
            scale,
            window: Window::FULL,
            relative_zero_index: None,
            logit_soft_cap: 0.0,
            name: None,
        }
    }

    /// The content bias `u`, added to the query against the keys.
    pub fn pos_bias_u(mut self, bias: Weight) -> RelPosSelfAttention {
        self.pos_bias_u = Some(bias);
        self
    }

    /// The position bias `v`, added to the query against the table.
    pub fn pos_bias_v(mut self, bias: Weight) -> RelPosSelfAttention {
        self.pos_bias_v = Some(bias);
        self
    }

    pub fn window(mut self, window: Window) -> RelPosSelfAttention {
        self.window = window;
        self
    }

    pub fn relative_zero_index(mut self, index: usize) -> RelPosSelfAttention {
        self.relative_zero_index = Some(index);
        self
    }

    pub fn logit_soft_cap(mut self, cap: f32) -> RelPosSelfAttention {
        self.logit_soft_cap = cap;
        self
    }

    /// `[heads, head_dim, P]`, from `pos_emb`.
    fn table(&self, b: &Builder) -> Option<[usize; 3]> {
        let shape = self.pos_emb.shape();
        match shape[..] {
            [h, d, p] if h > 0 && d > 0 && p > 0 => Some([h, d, p]),
            _ => {
                b.fail(Error::invalid(
                    "nn::RelPosSelfAttention",
                    format!("pos_emb must be [heads, head_dim, P], not {shape:?}"),
                ));
                None
            }
        }
    }

    /// Q, K and V split into heads, `[batch, time, heads, head_dim]` each: a
    /// streaming encoder puts cached K and V in front before
    /// [`attend`](RelPosSelfAttention::attend).
    pub fn project<'b>(&self, x: Value<'b>) -> (Value<'b>, Value<'b>, Value<'b>) {
        let b = x.builder();
        let dead = (b.dead(), b.dead(), b.dead());
        let Some([heads, head_dim, _]) = self.table(b) else { return dead };
        scoped(b, self.name.as_deref(), || {
            let Ok(dims) = x.dims() else { return dead };
            let [d0, d1, ..] = &dims[..] else { return dead };
            let head_shape = || [d0.clone(), d1.clone(), Dim::Fixed(heads), Dim::Fixed(head_dim)];
            let q = field(b, self.q_proj.name(), "q_proj", || self.q_proj.forward(x)).reshape(head_shape());
            let k = field(b, self.k_proj.name(), "k_proj", || self.k_proj.forward(x)).reshape(head_shape());
            let v = field(b, self.v_proj.name(), "v_proj", || self.v_proj.forward(x)).reshape(head_shape());
            (q, k, v)
        })
    }

    /// Attend and project out. `k` and `v` may be longer than `q` along time:
    /// that is attending over cached history.
    pub fn attend<'b>(&self, q: Value<'b>, k: Value<'b>, v: Value<'b>, mask: Option<Value<'b>>) -> Value<'b> {
        let b = q.builder();
        let Some([heads, head_dim, p]) = self.table(b) else { return b.dead() };
        scoped(b, self.name.as_deref(), || {
            let biased = |name, bias: &Option<Weight>| match bias {
                Some(w) => q + b.param(name, w.clone()),
                None => q,
            };
            let q_u = biased("pos_bias_u", &self.pos_bias_u);
            let q_v = biased("pos_bias_v", &self.pos_bias_v);
            // [batch, heads, query, P]: every query against every relative offset.
            let rel = q_v.permute(&[0, 2, 1, 3]).matmul(b.param("pos_emb", self.pos_emb.clone()));
            let bias = match mask {
                None => None,
                Some(m) => {
                    let Ok(dims) = m.dims() else { return b.dead() };
                    let [rows, cols] = &dims[..] else { return b.dead() };
                    Some(m.reshape([Dim::Fixed(1), Dim::Fixed(1), rows.clone(), cols.clone()]))
                }
            };
            let opts = graph::Attention {
                window: self.window,
                logit_soft_cap: self.logit_soft_cap,
                rel: Some(rel),
                rel_zero_index: self.relative_zero_index.unwrap_or(p / 2),
                bias,
                ..graph::Attention::new(self.scale)
            };
            let out = q_u.attention(k, v, opts);
            let Ok(dims) = out.dims() else { return b.dead() };
            let [d0, d1, ..] = &dims[..] else { return b.dead() };
            let merged = out.reshape([d0.clone(), d1.clone(), Dim::Fixed(heads * head_dim)]);
            field(b, self.o_proj.name(), "o_proj", || self.o_proj.forward(merged))
        })
    }

    /// `x` is `[batch, time, heads * head_dim]`; so is the result.
    pub fn forward<'b>(&self, x: Value<'b>, mask: Option<Value<'b>>) -> Value<'b> {
        let (q, k, v) = self.project(x);
        self.attend(q, k, v, mask)
    }
}

named!(Attention, RelPosSelfAttention);

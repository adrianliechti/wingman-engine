package qwen

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
)

// Qwen4 uses a recurrent gated delta network between layers of indexed
// attention. Up to the indexer's token budget every causal key is selected.
type Config struct {
	NVFP4        bool `json:"-"`
	MTPLayers    int  `json:"mtp_num_hidden_layers"`
	MTPDedicated bool `json:"mtp_use_dedicated_embeddings"`
	MTP          struct {
		Types []string `json:"layer_types"`
		Theta float64  `json:"rope_theta"`
	} `json:"mtp"`
	IndexDim    int      `json:"indexer_head_dim"`
	IndexHeads  int      `json:"indexer_n_heads"`
	IndexKV     int      `json:"indexer_kv_heads"`
	Ratio       int      `json:"indexer_compress_ratio"`
	Types       []string `json:"layer_types"`
	Streams     int      `json:"hc_count"`
	Rank        int      `json:"hc_lowrank"`
	Experts     int      `json:"num_experts"`
	Top         int      `json:"num_experts_per_tok"`
	ExpertWidth int      `json:"moe_intermediate_size"`
	SharedWidth int      `json:"shared_expert_intermediate_size"`
	KHeads      int      `json:"linear_num_key_heads"`
	VHeads      int      `json:"linear_num_value_heads"`
	KDim        int      `json:"linear_key_head_dim"`
	VDim        int      `json:"linear_value_head_dim"`
	Conv        int      `json:"linear_conv_kernel_dim"`
	Budget      int      `json:"indexer_budget"`
	PLE         []int    `json:"ple_layer_ids"`
	PLEDim      int      `json:"ple_embed_dim"`
	PLEConv     int      `json:"ple_conv_kernel_size"`
	Parts       int      `json:"split_ngram_parts"`
	Ngram       int      `json:"ngram_size"`
	NHeads      int      `json:"heads_per_ngram"`
	Gate        string   `json:"output_gate_type"`
	NormTop     *bool    `json:"norm_topk_prob"`
	Rope        struct {
		Theta    float64 `json:"rope_theta"`
		Fraction float64 `json:"partial_rotary_factor"`
		Kind     string  `json:"rope_type"`
	} `json:"rope_parameters"`
}

func (q *Config) Validate(c graph.Config) error {
	if len(q.Types) != c.Layers || q.Streams < 1 || q.Streams > 8 || q.Rank < 1 || q.Rank > 4096 ||
		q.Experts < 1 || q.Experts > 512 || q.Top < 1 || q.Top > min(q.Experts, 16) || q.SharedWidth != q.ExpertWidth ||
		q.KHeads <= 0 || q.VHeads <= 0 || q.VHeads%q.KHeads != 0 || q.VHeads > 128 ||
		q.KDim != q.VDim || q.KDim < 2 || q.KDim > 256 || q.Conv != 4 || q.Budget <= 0 || q.Budget > 2048 || q.Budget%4 != 0 || q.Ratio != 4 || q.IndexDim*2 != c.Dim || q.IndexHeads < 1 || q.IndexHeads > 16 || q.IndexKV != 1 ||
		len(q.PLE) != 1 || q.PLE[0] < 1 || q.PLE[0] > c.Layers || q.PLEConv != 4 || q.Ngram != 3 ||
		q.NHeads < 1 || q.NHeads > 64 || q.PLEDim != c.Hidden || q.PLEDim%(2*q.NHeads) != 0 || q.Parts < 1 || q.Parts > 1024 ||
		q.Gate != "sigmoid" || q.Rope.Kind != "default" || q.Rope.Fraction != 0.25 || c.Dim%8 != 0 || c.Tied ||
		(q.NormTop != nil && !*q.NormTop) {
		return errors.New("unsupported qwen4_moe text configuration")
	}
	for _, kind := range q.Types {
		if kind != "linear_attention" && kind != "full_attention" {
			return fmt.Errorf("unsupported qwen4_moe attention %q", kind)
		}
	}
	return nil
}

func (q *Config) Plan(c graph.Config, s *checkpoint.Snapshot, limit int) (*graph.Program, error) {
	return q.plan(c, s, limit, false)
}

// MaxDraftTokens bounds the verification block and its rollback states.
const MaxDraftTokens = 3

// PlanMTP adds the checkpoint's single next-token predictor. It shares the
// target embedding, output head and scratch buffers, and owns its own KV.
func (q *Config) PlanMTP(c graph.Config, s *checkpoint.Snapshot, limit int) (*graph.Program, error) {
	if q.MTPLayers != 1 || q.MTPDedicated || !slices.Equal(q.MTP.Types, []string{"full_attention"}) || q.MTP.Theta != q.Rope.Theta {
		return nil, errors.New("MTP requires one Qwen4 full-attention predictor with shared embeddings")
	}
	return q.plan(c, s, limit, true)
}

func (q *Config) plan(c graph.Config, s *checkpoint.Snapshot, limit int, mtp bool) (*graph.Program, error) {

	h, streams, rank := c.Hidden, q.Streams, q.Rank
	hc := h * streams
	d, heads, kv := c.Dim, c.Heads, c.KVHeads*c.Dim
	f, experts, top := q.ExpertWidth, q.Experts, q.Top
	kd, vd := q.KHeads*q.KDim, q.VHeads*q.VDim
	p := &graph.Program{Config: c}
	var err error
	alloc := p.Alloc
	get := func(name string, shape ...int) *graph.Buffer {
		t, ok := s.Tensors[name]
		n := 1
		for _, d := range shape {
			n *= d
		}
		b := alloc(n)
		b.Name, b.Tensor = name, t
		b.Vector = len(shape) == 1 || (len(shape) == 3 && shape[1] == 1)
		b.Expert = len(shape) == 3 && !b.Vector
		b.Keep = b.Vector || (len(shape) == 2 && shape[0] <= max(q.Experts, q.Rank))
		if err == nil {
			switch {
			case q.NVFP4 && b.Expert && !strings.HasPrefix(name, "mtp."):
				b.Packed, err = s.RoutedNVFP4(name, shape[0], shape[1], shape[2])
			case !ok || !t.Float() && t.StoredBits() == 0 || !slices.Equal(t.Shape, shape) || n > 1<<32-1:
				err = fmt.Errorf("qwen4_moe %s: expected floating point %v, got %s %v", name, shape, t.DType, t.Shape)
			}
		}
		return b
	}
	op := p.Op
	project := func(out, x *graph.Buffer, name string, rows, cols int) {
		op("project", out, x, nil, get(name+".weight", rows, cols), rows, cols, 0, 0)
	}
	norm := func(dst, x *graph.Buffer, name string) {
		op("rms", dst, x, get(name+".weight", hc), nil, streams, h, 0, 0)
	}
	x, normed, mixed, inject := alloc(hc), alloc(hc), alloc(h), alloc(streams)
	low, high, result := alloc(rank), alloc(hc), alloc(h)
	mixer := func(prefix string, final bool) {
		norm(normed, x, prefix+"hc_norm")
		if !final {
			project(inject, normed, prefix+"block_inject_weight", streams, hc)
		}
		project(low, normed, prefix+"input_mix_weight_down", rank, hc)
		op("silu", low, low, nil, nil, 1, rank, streams, 0)
		project(high, low, prefix+"input_mix_weight_up", hc, rank)
		op("mix_streams", mixed, normed, high, nil, 1, h, streams, 0)
	}
	combine := func() { op("inject", x, result, inject, nil, streams, h, streams, 0) }
	const base = "model.language_model."
	embedding := get(base+"embed_tokens.weight", c.Vocab, h)
	op("embed4", x, nil, nil, embedding, streams, h, 0, 0)
	router, chosen, expertIn, expertOut := alloc(experts), alloc(2*top), alloc(top*f), alloc(h)
	gate, up, shared, shareGate := alloc(f), alloc(f), alloc(h), alloc(1)
	qkv, z, a, b, decay, gated := alloc(2*kd+vd), alloc(vd), alloc(q.VHeads), alloc(q.VHeads), alloc(q.VHeads), alloc(vd)
	query, key, rot, context := alloc(heads*d*2), alloc(kv), alloc(heads*d), alloc(heads*d)
	score := alloc(heads * limit)
	layer := func(prefix, kind string, lexical, predictor bool) {
		if lexical {
			sname := prefix + "ple."
			if err == nil {
				p.Table, err = q.ngramLayout(s, sname+"ple_embedding.", c)
			}
			p.Lexical = alloc(h)
			k, v, qn, kn, val, vn, conv := alloc(hc), alloc(h), alloc(hc), alloc(hc), alloc(hc), alloc(hc), alloc(10*hc)
			project(k, p.Lexical, sname+"key_proj", hc, h)
			project(v, p.Lexical, sname+"value_proj", h, h)
			norm(kn, k, sname+"norm_key")
			norm(qn, x, sname+"norm_query")
			op("ple", val, qn, kn, v, streams, h, 0, 0)
			norm(vn, val, sname+"norm_conv")
			op("conv", conv, vn, get(sname+"conv1d.weight", hc, 1, 4), nil, 32, hc, 3, 0)
			op("add", x, x, val, nil, 1, hc, 0, 0)
			op("add", x, x, conv, nil, 1, hc, 0, 0)
		}
		mixer(prefix+"attn_hyper_connection.", false)
		if kind == "linear_attention" {
			aName := prefix + "linear_attn."
			project(qkv, mixed, aName+"in_proj_qkv", 2*kd+vd, h)
			project(z, mixed, aName+"in_proj_z", vd, h)
			project(a, mixed, aName+"in_proj_a", q.VHeads, h)
			project(b, mixed, aName+"in_proj_b", q.VHeads, h)
			op("decay", decay, a, get(aName+"A_log", q.VHeads), get(aName+"dt_bias", q.VHeads), 1, q.VHeads, 0, 0)
			conv := alloc(4 * (2*kd + vd))
			op("conv", conv, qkv, get(aName+"conv1d.weight", 2*kd+vd, 1, 4), nil, 32, 2*kd+vd, 1, 0)
			op("l2", conv, conv, nil, nil, 2*q.KHeads, q.KDim, 0, 0)
			state := alloc(vd * (q.KDim + 1))
			op("delta", state, conv, decay, b, vd, q.KDim, kd, q.VHeads/q.KHeads)
			op("gated_rms", gated, state, z, get(aName+"norm.weight", q.VDim), q.VHeads, q.VDim, 0, 0)
			project(result, gated, aName+"out_proj", h, vd)
		} else {
			aName := prefix + "self_attn."
			keys, values := alloc(limit*kv), alloc(limit*kv)
			keys.KVRows, values.KVRows = limit, limit
			p.KVBytesPerToken += int64(kv*8 + q.IndexDim)
			project(key, mixed, aName+"k_proj", kv, h)
			op("project", values, mixed, nil, get(aName+"v_proj.weight", kv, h), kv, h, kv, 0)
			op("rope4", keys, key, get(aName+"k_norm.weight", d), nil, c.KVHeads, d, kv, 1)
			// Pooling and keys are also needed for historical predictor
			// rows. The queries and sparse selection only run at the tip.
			var mask, qk, iq, ik *graph.Buffer
			idx := aName + "indexer."
			dim, nh := q.IndexDim, q.IndexHeads
			groups := (limit + 3) / 4
			if limit > q.Budget {
				qk, iq, ik = alloc((nh+1)*dim), alloc(nh*dim), alloc(groups*dim)
				// Retain a partial sum for each possible end of a
				// predictor block. Speculative rows then never replace
				// the last committed sum before verification.
				slots := 0
				if predictor {
					slots = q.Ratio
				}
				avg := alloc((1 + max(1, slots)) * dim)
				mask = alloc(groups + 1)
				project(qk, mixed, idx+"index_qk_proj", (nh+1)*dim, h)
				op("pool", avg, qk, nil, nil, 1, dim, nh*dim, slots)
				op("rope4", ik, avg, get(idx+"k_layernorm.weight", dim), nil, 1, dim, dim, 4)
			}
			if predictor {
				p.Draft.Cache = len(p.Steps)
				if mask != nil {
					p.Draft.Pool = q.Ratio
				}
			}
			project(query, mixed, aName+"q_proj", 2*heads*d, h)
			op("rope4", rot, query, get(aName+"q_norm.weight", d), nil, heads, d, 0, 2)
			if mask != nil {
				ranks := alloc(groups)
				// The mask stays dense until one more full block is available.
				firstSparse := (q.Budget/4+1)*4 - 1
				op("rope4", iq, qk, get(idx+"q_layernorm.weight", dim), nil, nh, dim, 0, 3).MinPosition = firstSparse
				op("index_score", ranks, iq, ik, nil, groups, dim, q.Budget/4, nh).MinPosition = firstSparse
				op("select_blocks", mask, ranks, nil, nil, 1, groups, q.Budget/4, 0)
			}
			op("score", score, rot, keys, mask, heads, d, kv, heads/c.KVHeads)
			op("softmax", score, score, nil, nil, heads, d, 0, 0)
			op("mix", context, score, values, nil, heads*d, d, kv, heads/c.KVHeads)
			op("gate4", context, context, query, nil, heads, d, 0, 0)
			project(result, context, aName+"o_proj", h, heads*d)
		}
		combine()
		mixer(prefix+"mlp_hyper_connection.", false)
		m := prefix + "mlp."
		project(router, mixed, m+"gate", experts, h)
		op("route", chosen, router, nil, nil, 1, experts, top, 0)
		op("expert_in", expertIn, mixed, chosen, get(m+"experts.gate_up_proj", experts, 2*f, h), top*f, h, f, 0)
		op("expert_out", expertOut, expertIn, chosen, get(m+"experts.down_proj", experts, h, f), h, f, h, top)
		project(shareGate, mixed, m+"shared_expert_gate", 1, h)
		project(gate, mixed, m+"shared_expert.gate_proj", f, h)
		project(up, mixed, m+"shared_expert.up_proj", f, h)
		op("gate", gate, gate, up, nil, 1, f, 0, 0)
		project(shared, gate, m+"shared_expert.down_proj", h, f)
		op("shared", result, expertOut, shared, shareGate, 1, h, 0, 0)
		combine()
	}
	for i, kind := range q.Types {
		layer(fmt.Sprintf("%slayers.%d.", base, i), kind, i+1 == q.PLE[0], false)
	}
	var history *graph.Buffer
	if mtp {
		// Each prediction consumes the previous target row before the
		// final stream mixer and the embedding of the following token.
		history = alloc(limit * hc)
		// Keep one FP32 row per position. On Metal, grow this buffer with
		// the KV cache so a 128K window does not require 4 GiB at open.
		history.KVRows = limit
		op("tap", history, x, nil, nil, 1, hc, hc, 0)
	}
	p.Output = len(p.Steps)
	mixer(base+"hyper_connection_mixer.", true)
	logits, head := alloc(c.Vocab), get("lm_head.weight", c.Vocab, h)
	op("project", logits, mixed, nil, head, c.Vocab, h, 0, 0)
	if mtp {
		target := p.Steps
		p.Steps = nil
		p.Draft = &graph.Draft{Block: MaxDraftTokens + 1, Shortlist: 98304, SpecialStart: c.EOS}
		op("embed4", mixed, nil, nil, embedding, 1, h, 0, 0)
		op("rms", mixed, mixed, get("mtp.pre_fc_norm_embedding.weight", h), nil, 1, h, 0, 0)
		project(result, mixed, "mtp.fc_embedding", h, h)
		op("history", x, history, nil, nil, 1, hc, hc, 0)
		op("rms", normed, x, get("mtp.pre_fc_norm_hidden.weight", hc), nil, 1, hc, 0, 0)
		// Flatten streams into the batch so historical rows can use the
		// same tiled projection as the target. Broadcast the projected
		// embedding of each token across its residual streams.
		op("project", x, normed, nil, get("mtp.fc_hidden.weight", h, h), h, h, 0, streams)
		op("add", x, x, result, nil, 1, hc, h, 0)
		layer("mtp.layers.0.", "full_attention", false, true)
		// Feed the next prediction the four residual streams before
		// mixing. Target verification overwrites this provisional row.
		op("tap", history, x, nil, nil, 1, hc, hc, hc)
		mixer("mtp.hyper_connection_mixer.", true)
		op("project", logits, mixed, nil, head, c.Vocab, h, 0, 0)
		p.Draft.Steps = p.Steps
		p.Steps = target
	}
	return p, err
}

// Package mistral implements the text decoder of Mistral 5 Nano Preview.
package mistral

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
)

// Indexer scores individual causal keys with a weighted sum of rectified
// head dot products. It has its own LayerNorm and key history.
type Indexer struct {
	Top     int     `json:"topk"`
	Heads   int     `json:"n_heads"`
	Dim     int     `json:"head_dim"`
	Epsilon float32 `json:"norm_eps"`
	Rope    int     `json:"rope_head_dim"`
	NoPE    bool    `json:"match_nope"`
	SSMax   bool    `json:"ssmax_scaling"`
}

func (d Indexer) supported() bool {
	return d.Top == 2048 && d.Heads == 4 && d.Dim == 128 && d.Epsilon == 1e-6 && d.Rope == 0 && d.NoPE && !d.SSMax
}

type Config struct {
	Vision json.RawMessage `json:"vision_encoder"`
	MTP    struct {
		Layers     int     `json:"n_layers"`
		Activation string  `json:"target_activation_layers"`
		Norm       string  `json:"norm_strategy"`
		MoE        bool    `json:"is_moe"`
		Shortcut   bool    `json:"shortcut_moe"`
		NoPE       string  `json:"nope"`
		DSA        Indexer `json:"dsa"`
	} `json:"mtp"`
	Pattern string  `json:"hybrid_layer_pattern"`
	NoPE    string  `json:"nope"`
	FFN     string  `json:"ffn_type"`
	Clamp   float32 `json:"squared_relu_tanh_clamp_scale"`
	DSA     Indexer `json:"dsa"`
	GDP     struct {
		Heads  int `json:"n_qk_heads"`
		Values int `json:"n_v_heads"`
		K      int `json:"qk_head_dim"`
		V      int `json:"v_head_dim"`
		Steps  int `json:"num_householder"`
		Conv   int `json:"conv_kernel_size"`
	} `json:"gdp"`
	MoE struct {
		Experts  int     `json:"num_experts"`
		Top      int     `json:"num_experts_per_tok"`
		Scale    float32 `json:"routed_scale"`
		Latent   int     `json:"expert_latent_dim"`
		Width    int     `json:"expert_hidden_dim"`
		Format   string  `json:"experts_fake_quant"`
		Shortcut bool    `json:"shortcut_moe_pos1"`
	} `json:"moe"`
	Residual struct {
		Wide struct {
			N         int `json:"num_residuals"`
			Retention struct {
				Max float32 `json:"max_forget"`
			} `json:"retention"`
		} `json:"wide_residual"`
	} `json:"residual"`
}

func Parse(data []byte) (graph.Config, *Config, error) {
	var m Config
	var d struct {
		H       int     `json:"dim"`
		F       int     `json:"hidden_dim"`
		Heads   int     `json:"n_heads"`
		KVHeads int     `json:"n_kv_heads"`
		Layers  int     `json:"n_layers"`
		Epsilon float32 `json:"norm_eps"`
	}
	var c graph.Config
	for _, target := range []any{&c, &m, &d} {
		if err := json.Unmarshal(data, target); err != nil {
			return c, nil, err
		}
	}
	c.Type = "mistral (params.json)"
	if m.Pattern == "" {
		return c, nil, nil
	}
	c.Type = "mistral5_nano"
	c.Hidden, c.Intermediate, c.Heads, c.KVHeads, c.Layers, c.Epsilon, c.EOS = d.H, d.F, d.Heads, d.KVHeads, d.Layers, d.Epsilon, 2
	return c, &m, nil
}

func (m *Config) Validate(c graph.Config) error {
	g, e, r := m.GDP, m.MoE, m.Residual.Wide
	if c.Hidden != 3072 || c.Intermediate != 12288 || c.Vocab != 262144 || c.Heads != 16 || c.KVHeads != 1 || c.Dim != 256 || c.Layers != 72 ||
		!m.DSA.supported() || m.NoPE != "nope" || m.FFN != "squared_relu" || m.Clamp != 16 || r.N != 3 || r.Retention.Max != 0.1 ||
		g.Heads != 24 || g.Values != 24 || g.K != 128 || g.V != 64 || g.Steps != 3 || g.Conv != 4 ||
		e.Experts != 512 || e.Top != 10 || e.Latent != 768 || e.Scale != 3.16 || e.Width != 4096 || e.Format != "mxfp4" || !e.Shortcut ||
		m.Pattern != "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-" {
		return errors.New("unsupported mistral5 configuration (expected Nano MXFP4 preview)")
	}
	return nil
}

func (m *Config) Plan(c graph.Config, s *checkpoint.Snapshot, limit int) (*graph.Program, error) {
	return m.plan(c, s, limit, false)
}

// PlanMTP adds the preview's single NoPE attention and routed predictor.
func (m *Config) PlanMTP(c graph.Config, s *checkpoint.Snapshot, limit int) (*graph.Program, error) {
	d := m.MTP
	if d.Layers != 1 || d.Activation != "-1" || d.Norm != "megatron" || !d.MoE || !d.Shortcut || d.NoPE != "nope" || d.DSA != m.DSA {
		return nil, errors.New("unsupported Mistral 5 MTP configuration")
	}
	return m.plan(c, s, limit, true)
}

func (m *Config) plan(c graph.Config, s *checkpoint.Snapshot, limit int, mtp bool) (*graph.Program, error) {
	p := &graph.Program{Config: c}
	var err error
	alloc := p.Alloc
	op := p.Op
	get := func(name string, vector bool, shape ...int) *graph.Buffer {
		n := 1
		for _, v := range shape {
			n *= v
		}
		b := alloc(n)
		b.Name, b.Tensor, b.Vector = name, s.Tensors[name], vector
		// Optional INT8 packing covers the large dense projections, embedding
		// and output head. Keep the router and small control matrices intact.
		b.Keep = vector || len(shape) != 2 || shape[0] <= m.MoE.Experts
		if err == nil && (!b.Tensor.Float() || !slices.Equal(b.Tensor.Shape, shape)) {
			err = fmt.Errorf("%s: expected float %v, got %s %v", name, shape, b.Tensor.DType, b.Tensor.Shape)
		}
		return b
	}
	project := func(dst, x *graph.Buffer, name string, rows, cols int) {
		op("project", dst, x, nil, get(name+".weight", false, rows, cols), rows, cols, 0, 0)
	}
	norm := func(dst, x *graph.Buffer, name string, n, d int) {
		op("rms", dst, x, get(name+".weight", true, n*d), nil, n, d, 0, graph.RMSPlain)
	}
	h, f, g, e := c.Hidden, c.Intermediate, m.GDP, m.MoE
	const streams = 3
	residual, x, shortcut, out := alloc(streams*h), alloc(h), alloc(h), alloc(h)
	read := func(dst *graph.Buffer, reader, weight string) {
		// Normalize in place so the GPU can omit the unnormalized store.
		op("m_read", dst, residual, get(reader+".read_logit", true, streams), nil, 1, h, streams, 0)
		norm(dst, dst, weight, 1, h)
	}
	write := func(prefix string) {
		op("m_write", residual, out, get(prefix+".write_logit", true, streams), get(prefix+".discount.retention_logit", true, streams), streams, h, 0, 0)
	}
	qd, kd, vd := g.Heads*g.K, g.Heads*g.K*g.Steps, g.Values*g.V
	raw := alloc(max(qd, kd, vd*g.Steps))
	qkv, decay, beta := alloc(qd+kd+vd*g.Steps), alloc(g.Values), alloc(g.Values*g.Steps)
	gate, gated := alloc(vd), alloc(vd)
	conv := func(a, name string, d int) *graph.Buffer {
		project(raw, x, a+"w"+name, d, h)
		b := alloc(4 * d)
		op("conv", b, raw, get(a+name+"_conv1d.weight", true, d, 4), nil, 32, d, 1, 0)
		return b
	}
	q := c.Heads * c.Dim
	idx := m.DSA
	if idx.Top < 1 || (limit > idx.Top && (idx.Heads < 1 || idx.Dim < 1 || idx.Epsilon <= 0)) {
		return nil, errors.New("invalid Mistral 5 indexer configuration")
	}
	query, mixed, score := alloc(q), alloc(q), alloc(c.Heads*min(limit, idx.Top))
	// The indexer is unnecessary if even the last token fits in the
	// selection budget. Otherwise only its key cache is layer-specific.
	var normed, rawKey, iq, weights, ranks, selected *graph.Buffer
	if limit > idx.Top {
		normed, rawKey = alloc(h), alloc(idx.Dim)
		iq, weights = alloc(idx.Heads*idx.Dim), alloc(idx.Heads)
		ranks, selected = alloc(limit), alloc(idx.Top)
	}
	layerNorm := func(dst, x *graph.Buffer, name string, width, stride int) {
		gain := get(name+".weight", true, width)
		bias := get(name+".bias", true, width)
		op("m_norm", dst, x, gain, bias, 1, width, stride, 0).Epsilon = idx.Epsilon
	}
	ff, router, chosen := alloc(f), alloc(e.Experts), alloc(2*e.Top)
	latent, expertIn, expertOut, shared := alloc(e.Latent), alloc(e.Top*e.Width), alloc(e.Latent), alloc(h)
	experts := func(pre, w string, rows, cols int) *graph.Buffer {
		b := alloc(rows * cols * e.Experts)
		b.Name = pre + "experts." + w
		if err == nil {
			b.Packed, err = s.Experts(pre+"experts", w, e.Experts, rows, cols)
		}
		return b
	}
	attention := func(a string, predictor bool) {
		d := c.Dim
		keys, values := alloc(d*limit), alloc(d*limit)
		keys.KVRows, values.KVRows = limit, limit
		p.KVBytesPerToken += int64(8 * d)
		op("project", keys, x, nil, get(a+"wk.weight", false, d, h), d, h, d, 0)
		op("project", values, x, nil, get(a+"wv.weight", false, d, h), d, h, d, 0)
		pre := a + "indexer."
		var indexKeys *graph.Buffer
		if selected != nil {
			indexKeys = alloc(limit * idx.Dim)
			indexKeys.KVRows = limit
			p.KVBytesPerToken += int64(4 * idx.Dim)
			project(rawKey, x, pre+"wk", idx.Dim, h)
			layerNorm(indexKeys, rawKey, pre+"k_norm", idx.Dim, idx.Dim)
		}
		if predictor {
			// The predictor can lazily fill both kinds of key history
			// without evaluating queries for those earlier tokens.
			p.Draft.Cache = len(p.Steps)
		}
		if selected != nil {
			// Until the first sparse row, attention reads all keys. Keep
			// building the key history above, including for the predictor.
			start := len(p.Steps)
			layerNorm(normed, x, pre+"q_input_norm", h, 0)
			project(iq, normed, pre+"wq_b", idx.Heads*idx.Dim, h)
			project(weights, x, pre+"weights_proj", idx.Heads, h)
			op("m_index", ranks, iq, indexKeys, weights, 1, idx.Dim, idx.Top, idx.Heads)
			op("m_select", selected, ranks, nil, nil, 1, limit, idx.Top, 0)
			for i := start; i < len(p.Steps); i++ {
				p.Steps[i].MinPosition = idx.Top
			}
		}
		project(query, x, a+"wq", q, h)
		attend := func(step *graph.Step) {
			if selected != nil {
				step.Window = idx.Top
				step.Indirect = step.W != nil
			}
		}
		attend(op("score", score, query, keys, selected, c.Heads, d, d, c.Heads))
		attend(op("softmax", score, score, nil, nil, c.Heads, d, 0, 0))
		attend(op("mix", mixed, score, values, selected, q, d, d, c.Heads))
		project(out, mixed, a+"wo", h, q)
	}
	route := func(pre string) {
		project(router, shortcut, pre+"gate", e.Experts, h)
		op("m_route", chosen, router, get(pre+"router_biases", true, e.Experts), nil, 1, e.Experts, e.Top, 0)
		project(latent, shortcut, pre+"routed_expert_down_proj", e.Latent, h)
		op("expert_in", expertIn, latent, chosen, experts(pre, "w1", e.Width, e.Latent), e.Top*e.Width, e.Latent, e.Width, 0)
		op("expert_out", expertOut, expertIn, chosen, experts(pre, "w2", e.Latent, e.Width), e.Latent, e.Width, e.Latent, e.Top)
		norm(latent, expertOut, pre+"routed_expert_norm", 1, e.Latent)
		project(out, latent, pre+"routed_expert_up_proj", h, e.Latent)
		project(ff, x, pre+"shared_experts.w1", e.Width, h)
		op("m_sqrelu", ff, ff, nil, nil, 1, e.Width, 0, 0)
		project(shared, ff, pre+"shared_experts.w2", h, e.Width)
		op("add", out, out, shared, nil, 1, h, 0, 0)
	}
	embedding := get("tok_embeddings.weight", false, c.Vocab, h)
	op("embed4", residual, nil, nil, embedding, streams, h, 0, 0)
	for i, ch := range m.Pattern {
		if ch == 'E' {
			continue
		}
		pre := fmt.Sprintf("layers.%d.", i)
		moe := i+1 < len(m.Pattern) && m.Pattern[i+1] == 'E'
		// Paired experts read the residual before the mixer; the shared
		// branch reads the updated residual. Their weights are independent.
		if moe {
			read(shortcut, pre+"shortcut_moe_reader", pre+"shortcut_moe_pre_norm")
		}
		if ch != '-' {
			read(x, pre+"attention_connection.reader", pre+"attention_norm")
			a := pre + "attention."
			if ch == 'M' {
				qc, kc, vc := conv(a, "q", qd), conv(a, "k", kd), conv(a, "v", vd*g.Steps)
				op("l2", qc, qc, nil, nil, g.Heads, g.K, 0, 0)
				op("l2", kc, kc, nil, nil, g.Heads*g.Steps, g.K, 0, 0)
				op("m_qkv", qkv, qc, kc, vc, 1, qd, kd, vd*g.Steps)
				project(decay, x, a+"w_decay", g.Values, h)
				op("decay", decay, decay, get(a+"decay.A_log", true, g.Values), get(a+"decay.dt_bias", true, g.Values), 1, g.Values, 0, 0)
				project(beta, x, a+"w_beta", g.Values*g.Steps, h)
				state := alloc(vd * (g.K + 1))
				op("m_gdp", state, qkv, decay, beta, vd, g.K, g.V, g.Steps)
				project(gate, x, a+"wo_gate", vd, h)
				op("gate", gated, gate, state, nil, 1, vd, 0, 0)
				norm(gated, gated, a+"o_norm", g.Values, g.V)
				project(out, gated, a+"wo", h, vd)
			} else {
				attention(a, false)
			}
			write(pre + "attention_connection.writer")
		}
		if !moe && ch != '-' {
			continue
		}
		read(x, pre+"ffn_connection.reader", pre+"ffn_norm")
		if moe {
			route(pre)
		} else {
			project(ff, x, pre+"ffn.ffn.w1", f, h)
			op("m_sqrelu", ff, ff, nil, nil, 1, f, 0, 0)
			project(out, ff, pre+"ffn.ffn.w2", h, f)
		}
		write(pre + "ffn_connection.writer")
	}
	p.Output = len(p.Steps)
	read(x, "wide_residual_readout", "norm")
	var history *graph.Buffer
	if mtp {
		// Unlike the target residual, the predictor consumes a single
		// normalized hidden vector per preceding token.
		history = alloc(h * limit)
		history.KVRows = limit
		op("tap", history, x, nil, nil, 1, h, h, 0)
		p.Output = len(p.Steps)
	}
	logits, head := alloc(c.Vocab), get("output.weight", false, c.Vocab, h)
	op("project", logits, x, nil, head, c.Vocab, h, 0, 0)
	if mtp {
		target := p.Steps
		p.Steps = nil
		p.Draft = &graph.Draft{Block: 2, Shortlist: 98304, SpecialStart: c.Vocab}
		const pre = "mtp_layers.0."
		cat, hidden, tmp := alloc(2*h), alloc(h), alloc(h)
		op("embed4", x, nil, nil, embedding, 1, h, 0, 0)
		norm(tmp, x, "mtp_norm_e", 1, h)
		op("tap", cat, tmp, nil, nil, 1, h, 0, 0)
		op("history", x, history, nil, nil, 1, h, h, 0)
		norm(tmp, x, "mtp_norm_h", 1, h)
		op("tap", cat, tmp, nil, nil, 1, h, 0, h)
		project(hidden, cat, "mtp_linear", h, 2*h)
		norm(x, hidden, pre+"attention_norm", 1, h)
		attention(pre+"attention.", true)
		norm(shortcut, hidden, pre+"shortcut_moe_pre_norm", 1, h)
		op("add", hidden, hidden, out, nil, 1, h, 0, 0)
		norm(x, hidden, pre+"ffn_norm", 1, h)
		route(pre)
		op("add", hidden, hidden, out, nil, 1, h, 0, 0)
		norm(x, hidden, "mtp_norm", 1, h)
		op("project", logits, x, nil, head, c.Vocab, h, 0, 0)
		p.Draft.Steps, p.Steps = p.Steps, target
	}
	return p, err
}

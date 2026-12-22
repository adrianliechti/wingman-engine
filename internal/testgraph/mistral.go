// Package testgraph builds small deterministic programs for backend tests.
package testgraph

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/pkg/model/mistral"
)

// Mistral builds a tiny language graph with one GDP block, a routed MoE,
// one attention block and a dense FFN.
func Mistral(t testing.TB, mtp bool) *graph.Program {
	t.Helper()
	dir := t.TempDir()
	const h, vocab = 64, 272
	cfg := graph.Config{Type: "mistral5_nano", Hidden: h, Intermediate: 128, Vocab: vocab, Heads: 1, KVHeads: 1, Dim: 128, Epsilon: 1e-5}
	m := &mistral.Config{Pattern: "ME*-", DSA: mistral.Indexer{Top: 12, Heads: 4, Dim: 128, Epsilon: 1e-6}}
	m.GDP.Heads, m.GDP.Values, m.GDP.K, m.GDP.V, m.GDP.Steps = 1, 1, 128, 64, 3
	m.MoE.Experts, m.MoE.Top, m.MoE.Latent, m.MoE.Width = 4, 2, h, 128
	s := &checkpoint.Snapshot{Tensors: map[string]checkpoint.Tensor{}}
	path := filepath.Join(dir, "weights")
	var data []byte
	rng := rand.New(rand.NewPCG(7, 3))
	tensor := func(name, dtype string, shape ...int) {
		off := len(data)
		n := 1
		for _, d := range shape {
			n *= d
		}
		for range n {
			if dtype == "U8" {
				v := byte(rng.Uint32())
				if shape[1] <= 4 {
					v = byte(121 + rng.Uint32()%3)
				}
				data = append(data, v)
			} else {
				v := (rng.Float32() - 0.5) * 0.2
				if len(shape) == 1 && n >= h {
					v += 1
				}
				data = binary.LittleEndian.AppendUint32(data, math.Float32bits(v))
			}
		}
		s.Tensors[name] = checkpoint.Tensor{DType: dtype, Shape: shape, File: path, Offset: int64(off), Size: int64(len(data) - off)}
	}
	add := func(name string, dims ...int) { tensor(name, "F32", dims...) }
	add("tok_embeddings.weight", vocab, h)
	add("wide_residual_readout.read_logit", 3)
	add("norm.weight", h)
	add("output.weight", vocab, h)
	route := func(pre string) {
		add(pre+"shortcut_moe_pre_norm.weight", h)
		add(pre+"gate.weight", 4, h)
		add(pre+"router_biases", 4)
		add(pre+"routed_expert_down_proj.weight", h, h)
		add(pre+"routed_expert_up_proj.weight", h, h)
		add(pre+"routed_expert_norm.weight", h)
		add(pre+"shared_experts.w1.weight", 128, h)
		add(pre+"shared_experts.w2.weight", h, 128)
		for e := range 4 {
			for j, shape := range [][2]int{{128, h}, {h, 128}} {
				name := fmt.Sprintf("%sexperts.%d.w%d.weight", pre, e, j+1)
				tensor(name, "U8", shape[0], shape[1]/2)
				tensor(name+"_scale", "U8", shape[0], shape[1]/32)
			}
		}
	}
	attention := func(a string) {
		for _, proj := range []string{"wq", "wk", "wv"} {
			add(a+proj+".weight", 128, h)
		}
		add(a+"wo.weight", h, 128)
	}
	for _, i := range []int{0, 2, 3} {
		pre := fmt.Sprintf("layers.%d.", i)
		branch := func(name string) {
			add(pre+name+"_norm.weight", h)
			add(pre+name+"_connection.reader.read_logit", 3)
			add(pre+name+"_connection.writer.write_logit", 3)
			add(pre+name+"_connection.writer.discount.retention_logit", 3)
		}
		if i != 3 {
			branch("attention")
		}
		if i != 2 {
			branch("ffn")
		}
		a := pre + "attention."
		switch i {
		case 0:
			for j, name := range []string{"q", "k", "v"} {
				d := []int{128, 384, 192}[j]
				add(a+"w"+name+".weight", d, h)
				add(a+name+"_conv1d.weight", d, 4)
			}
			add(a+"w_decay.weight", 1, h)
			add(a+"decay.A_log", 1)
			add(a+"decay.dt_bias", 1)
			add(a+"w_beta.weight", 3, h)
			add(a+"wo_gate.weight", 64, h)
			add(a+"o_norm.weight", 64)
			add(a+"wo.weight", h, 64)
			add(pre+"shortcut_moe_reader.read_logit", 3)
			route(pre)
		case 2:
			attention(a)
		case 3:
			add(pre+"ffn.ffn.w1.weight", 128, h)
			add(pre+"ffn.ffn.w2.weight", h, 128)
		}
	}
	if mtp {
		m.MTP.Layers = 1
		m.MTP.Activation = "-1"
		m.MTP.Norm = "megatron"
		m.MTP.NoPE = "nope"
		m.MTP.MoE, m.MTP.Shortcut = true, true
		m.MTP.DSA = m.DSA
		add("mtp_linear.weight", h, 2*h)
		for _, name := range []string{"mtp_norm", "mtp_norm_e", "mtp_norm_h", "mtp_layers.0.attention_norm", "mtp_layers.0.ffn_norm"} {
			add(name+".weight", h)
		}
		attention("mtp_layers.0.attention.")
		route("mtp_layers.0.")
	}
	// Append the indexer weights last to keep the dense reference fixed.
	index := func(pre string) {
		for _, part := range []string{"weight", "bias"} {
			add(pre+"q_input_norm."+part, h)
			add(pre+"k_norm."+part, m.DSA.Dim)
		}
		add(pre+"wk.weight", m.DSA.Dim, h)
		add(pre+"wq_b.weight", m.DSA.Heads*m.DSA.Dim, h)
		add(pre+"weights_proj.weight", m.DSA.Heads, h)
	}
	rng = rand.New(rand.NewPCG(19, 42))
	index("layers.2.attention.indexer.")
	if mtp {
		index("mtp_layers.0.attention.indexer.")
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	plan := m.Plan
	if mtp {
		plan = m.PlanMTP
	}
	p, err := plan(cfg, s, 512)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

package engine

import (
	"context"
	"fmt"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/testgraph"
	"github.com/adrianliechti/wingman-engine/pkg/model/mistral"
)

func TestMistralOptionalThinking(t *testing.T) {
	e := &Engine{cfg: config{M5: new(mistral.Config)}}
	req := Request{Thinking: true, Tools: []Tool{{Name: "read"}}}
	for _, start := range [][]string{nil, {"[THINK]", "private", "[/THINK]"}} {
		r := e.recipient(req, req.effort() != "off")
		for _, piece := range start {
			if visible, call, err := r.Push(piece); visible || call != nil || err != nil {
				t.Fatal(piece, visible, call, err)
			}
		}
		if visible, call, err := r.Push("Hello"); !visible || call != nil || err != nil {
			t.Fatal("lost visible reply", start, call, err)
		}
	}
	r := e.recipient(req, req.effort() != "off")
	for _, piece := range []string{"[TOOL_CALLS]", "read", "[ARGS]", "{}"} {
		if visible, call, err := r.Push(piece); err != nil || visible || call != nil {
			t.Fatal(piece, visible, call, err)
		}
	}
	visible, call, err := r.Push("</s>")
	if err != nil || visible || call == nil || call.Name != "read" || string(call.Arguments) != "{}" {
		t.Fatal("lost direct tool call", call, err)
	}
}

func TestMistral(t *testing.T) {
	p := testgraph.Mistral(t, false)
	ref, err := newCPU(p, Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer ref.Close()
	checkSessionSwitch(t, ref)
	ids := []int{1, 12, 23, 7, 10, 69}
	eval := func(pos int, ids []int) []float32 {
		logits, err := ref.Forward(context.Background(), ids, pos)
		if err != nil {
			t.Fatal(err)
		}
		return slices.Clone(logits)
	}
	want := eval(0, ids)
	eval(0, ids[:3])
	if sample(want, 0, nil) < 0 || !slices.Equal(want, eval(3, ids[3:])) {
		t.Fatal("Mistral split prompt changed logits")
	}
}

func checkMistralDevice(t *testing.T, backend string) {
	t.Helper()
	for _, bits := range []int{0, 8} {
		t.Run(fmt.Sprintf("mistral-dense%d", bits), func(t *testing.T) {
			p := testgraph.Mistral(t, false)
			opt := Options{Backend: backend, Context: 512, Bits: bits}
			ref, err := newCPU(p, opt)
			if err != nil {
				t.Fatal(err)
			}
			defer ref.Close()
			device, err := newGPU(p, opt)
			if err != nil {
				t.Fatal(err)
			}
			defer device.Close()
			checkDevice(t, device, ref, config{Config: p.Config}, bits, 1e-3, 32)
			checkPrefix(t, &Engine{cfg: config{M5: new(mistral.Config)}, run: device})
		})
	}
}

func TestMistralDensePacking(t *testing.T) {
	p := testgraph.Mistral(t, false)
	var r Report
	report(p, &r)
	var total, dense int64
	for _, b := range p.Buffers {
		if b.Packed != nil {
			total += int64(b.Packed.Size())
		} else if b.Name != "" {
			total += b.Tensor.Size
			if b.Bits(8, 0) == 8 {
				if b.Vector || b.Tensor.Shape[0] <= 4 {
					t.Fatalf("packed a control tensor %s", b.Name)
				}
				dense += b.Tensor.Size - b.Tensor.Bytes(8)
			}
		}
	}
	if dense <= 0 || r.WeightBytes4 != total || r.WeightBytes8 != total-dense {
		t.Fatalf("source %d, saving %d, report %+v", total, dense, r)
	}
}

func TestMistralIndexHistory(t *testing.T) {
	cfg, m, err := mistral.Parse([]byte(`{"hybrid_layer_pattern":"*","max_position_embeddings":1048576,"dsa":{"topk":2048,"n_heads":4,"head_dim":128,"norm_eps":1e-6}}`))
	if err != nil || cfg.MaxLen != 1048576 || m.DSA.Top != 2048 || m.DSA.Dim != 128 || m.DSA.Heads != 4 || m.DSA.Epsilon != 1e-6 {
		t.Fatal("invalid indexer configuration", cfg, m, err)
	}
	p := testgraph.Mistral(t, true)
	if p.KVBytesPerToken != 2*(8*128+4*128) {
		t.Fatal("missing index key history", p.KVBytesPerToken)
	}
	pitch := p.Pitches()
	for _, steps := range [][]graph.Step{p.Steps, p.Draft.Steps} {
		found := false
		for _, op := range steps {
			if op.Kind == "m_index" {
				found = true
				if op.MinPosition != op.Stride {
					t.Fatal("wrong dense prefix length")
				}
				if pitch[op.Y] != 0 || pitch[op.W] != 4 || pitch[op.Dst] != 512 {
					t.Fatal("wrong index cache lifetime")
				}
			}
		}
		if !found {
			t.Fatal("no sparse indexer")
		}
	}
	last := p.Draft.Steps[p.Draft.Cache-1]
	if last.Kind != "m_norm" || last.Stride != 128 || last.MinPosition != 0 {
		t.Fatal("MTP cache must include normalized index keys")
	}
}

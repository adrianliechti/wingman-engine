//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/testgraph"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
	"github.com/adrianliechti/wingman-engine/pkg/model/gemma"
	"github.com/adrianliechti/wingman-engine/pkg/model/inkling"
	"github.com/adrianliechti/wingman-engine/pkg/model/muse"
)

func TestGPUDecodeBatch(t *testing.T) {
	if Backend != "scalar-test" && os.Getenv("WINGMAN_TEST_GPU") != Backend {
		t.Skip("run task test-gpu")
	}
	const limit = 128
	run := func(t *testing.T, p *graph.Program, err error, bits, kv, limit int, restore ...int) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		if err := p.PackKV(kv); err != nil {
			t.Fatal(err)
		}
		r, err := New(p, Options{
			Backend: Backend, Context: limit, KVBits: kv, MTP: p.Draft != nil, CUDAGraphs: Backend == "cuda",
			WeightOptions: graph.WeightOptions{Bits: bits, Mapped: true},
		})
		if err != nil {
			t.Fatal(err)
		}
		defer r.Close()
		checkBatch(t, r.(*Executor), restore)
	}
	cfg, q, snap := qwenFixture(t, testmodel.MTP)
	for _, tc := range []struct {
		name     string
		bits, kv int
		mtp      bool
	}{
		{"qwen", 4, 32, false},
		{"qwen-mtp", 4, 4, true},
		{"qwen-int8", 8, 8, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			plan := q.Plan
			if tc.mtp {
				plan = q.PlanMTP
			}
			p, err := plan(cfg, snap, limit)
			run(t, p, err, tc.bits, tc.kv, limit)
		})
	}
	t.Run("qwen-bf16", func(t *testing.T) {
		// Wide has a 1024-row BF16 query projection as well as narrow
		// mixers. Exercise both CUDA decode paths at every group size.
		c, m, s := qwenFixture(t, testmodel.Wide)
		p, err := m.Plan(c, s, limit)
		run(t, p, err, 0, 32, limit)
	})
	t.Run("qwen-compact", func(t *testing.T) {
		c, m, s := qwenFixture(t, testmodel.Compact)
		c.PromptBatch = maxDecodeRows
		p, err := m.Plan(c, s, c.MaxLen)
		// Mix dense and compact attention, then grow KV in a cached plan.
		run(t, p, err, 4, 32, c.MaxLen, 0, 2046, 2047, 2050, 2051, 2052, 4094, 4096)
	})
	t.Run("gemma", func(t *testing.T) {
		raw, s := fixture(t, func(dir string) error { return testmodel.Gemma(dir, true, false) })
		c, g, err := gemma.Parse(raw)
		if err != nil {
			t.Fatal(err)
		}
		p, err := g.Plan(c, s, limit)
		run(t, p, err, 4, 8, limit)
	})
	for _, tc := range []struct {
		name  string
		write func(string) error
	}{{"muse", testmodel.Muse}, {"muse-nvfp4", testmodel.MuseNVFP4}} {
		t.Run(tc.name, func(t *testing.T) {
			raw, s := fixture(t, tc.write)
			c, m, err := muse.Parse(raw)
			if err != nil {
				t.Fatal(err)
			}
			p, err := m.Plan(c, s, limit)
			run(t, p, err, 0, 32, limit)
		})
	}
	t.Run("mistral", func(t *testing.T) {
		run(t, testgraph.Mistral(t, false), nil, 8, 4, 512)
	})
	t.Run("inkling", func(t *testing.T) {
		raw, s := fixture(t, testmodel.Inkling)
		c, m, err := inkling.Parse(raw)
		if err != nil {
			t.Fatal(err)
		}
		p, err := m.Plan(c, s, limit)
		run(t, p, err, 0, 32, limit)
	})
}

func checkBatch(t *testing.T, b *Executor, pos []int) {
	t.Helper()
	ctx := context.Background()
	original := b.Session()
	var grouped, serial [maxDecodeRows]graph.Session
	var seed []byte
	if len(pos) == 0 {
		pos = []int{0, 2, 3, 6, 8, 15, 16, 67}
	} else {
		// Restore deterministic histories without prefilling 16 long prompts.
		seed = make([]byte, b.HistoryBytes(slices.Max(pos), true))
		for i := range len(seed) / 4 {
			binary.LittleEndian.PutUint32(seed[4*i:], math.Float32bits(float32(i%199-99)/256))
		}
	}
	for i, start := range pos {
		ids := make([]int, start)
		for j := range ids {
			ids[j] = 1 + (i*17+j)%127
		}
		for _, state := range []*graph.Session{&grouped[i], &serial[i]} {
			s, err := b.NewSession()
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			*state = s
			b.BindSession(s)
			if seed != nil {
				if err := b.LoadHistory(ctx, bytes.NewReader(seed), ids, true); err != nil {
					t.Fatal(err)
				}
			} else if start > 0 {
				if _, err := b.Forward(ctx, ids, 0); err != nil {
					t.Fatal(err)
				}
			}
		}
	}
	b.BindSession(original)
	// Mix dense and sparse attention positions, including the first
	// pooled index rows. Reuse plans with a different set of sessions.
	for step, n := range []int{2, 4, 8, 3, 2, 4, 5, 6, 7, 8} {
		rows := make([]graph.DecodeRow, n)
		want := make([][]float32, n)
		for i := range n {
			id := (i*3 + step) % len(grouped)
			token := 1 + (step*31+id*19)%129
			b.BindSession(serial[id])
			scores, err := b.Forward(ctx, []int{token}, pos[id])
			if err != nil {
				t.Fatal(err)
			}
			want[i] = slices.Clone(scores)
			rows[i] = graph.DecodeRow{Session: grouped[id], Token: token, Pos: pos[id], Logits: make([]float32, len(scores))}
			pos[id]++
		}
		b.BindSession(original)
		if step == 0 {
			invalid := slices.Clone(rows)
			invalid[1].Session = rows[0].Session
			if handled, err := b.ForwardBatch(ctx, invalid); handled || err != nil {
				t.Fatalf("duplicate session: handled=%t, err=%v", handled, err)
			}
			canceled, cancel := context.WithCancel(ctx)
			cancel()
			if _, err := b.ForwardBatch(canceled, rows); !errors.Is(err, context.Canceled) {
				t.Fatalf("canceled batch: %v", err)
			}
		}
		if handled, err := b.ForwardBatch(ctx, rows); !handled || err != nil {
			t.Fatalf("step %d handled=%t: %v", step, handled, err)
		}
		if b.Session() != original {
			t.Fatal("batch changed bound session")
		}
		for i, row := range rows {
			for j, w := range want[i] {
				if v := row.Logits[j]; v != w {
					t.Fatalf("step %d batch %d row %d pos %d logit %d: got %g, serial %g", step, n, i, row.Pos, j, v, w)
				}
			}
		}
	}
	// Check that ordinary execution can resume each independent history.
	for i, start := range pos {
		b.BindSession(serial[i])
		scores, err := b.Forward(ctx, []int{55}, start)
		if err != nil {
			t.Fatal(err)
		}
		want := slices.Clone(scores)
		b.BindSession(grouped[i])
		got, err := b.Forward(ctx, []int{55}, start)
		if err != nil || !slices.Equal(got, want) {
			t.Fatalf("row %d changed after batch: %v", i, err)
		}
	}
	b.BindSession(original)
}

// BenchmarkGPUDecodeBatch measures dispatch and readback on a small Qwen
// fixture. One row uses ordinary Forward, larger groups use ForwardBatch.
func BenchmarkGPUDecodeBatch(b *testing.B) {
	if os.Getenv("WINGMAN_TEST_GPU") != Backend {
		b.Skip("set WINGMAN_TEST_GPU to the native backend")
	}
	const limit = 128
	c, q, snap := qwenFixture(b, testmodel.Wide)
	p, err := q.Plan(c, snap, limit)
	if err != nil {
		b.Fatal(err)
	}
	r, err := New(p, Options{Backend: Backend, Context: limit, KVBits: 32, WeightOptions: graph.WeightOptions{Bits: 4}})
	if err != nil {
		b.Fatal(err)
	}
	defer r.Close()
	ctx := context.Background()
	rows := make([]graph.DecodeRow, maxDecodeRows)
	for i := range rows {
		s, err := r.NewSession()
		if err != nil {
			b.Fatal(err)
		}
		defer s.Close()
		rows[i] = graph.DecodeRow{Session: s, Token: i + 1, Logits: make([]float32, c.Vocab)}
	}
	for _, n := range []int{1, 2, 4, 8} {
		b.Run(fmt.Sprintf("rows=%d", n), func(b *testing.B) {
			decode := func(step int) {
				if n == 1 {
					if _, err := r.Forward(ctx, []int{1}, step%limit); err != nil {
						b.Fatal(err)
					}
					return
				}
				for i := range n {
					rows[i].Pos = step % limit
				}
				if ok, err := r.(*Executor).ForwardBatch(ctx, rows[:n]); !ok || err != nil {
					b.Fatalf("batched decode handled=%t: %v", ok, err)
				}
			}
			decode(0)
			b.ReportAllocs()
			b.ResetTimer()
			for step := range b.N {
				decode(step + 1)
			}
			b.StopTimer()
			b.ReportMetric(float64(n*b.N)/b.Elapsed().Seconds(), "tok/s")
		})
	}
}

package engine

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/pkg/model"
	"github.com/adrianliechti/wingman-engine/pkg/model/mistral"
	"github.com/adrianliechti/wingman-engine/pkg/model/muse"
)

func BenchmarkMuseSampling(b *testing.B) {
	var e Engine
	e.cfg.Muse = &muse.Config{Multiplier: .196116135, Cap: 20}
	rng := rand.New(rand.NewPCG(1, 7))
	raw := make([]float32, 202048)
	for i := range raw {
		raw[i] = float32(rng.NormFloat64() * 30)
	}
	draw := e.sampler(Request{ModelSampling: true, Seed: 1})
	row := slices.Clone(raw)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		copy(row, raw)
		if draw(row) < 0 {
			b.Fatal("sampling failed")
		}
	}
}

func TestCappedShortlist(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 23))
	transform := model.SoftcapFunc(.196116135, 20)
	for trial := 0; trial < 40; trial++ {
		raw := make([]float32, 1000)
		for i := range raw {
			raw[i] = float32(rng.NormFloat64() * 30)
			if trial%3 == 1 {
				// Equal raw scores and distinct scores that saturate
				// to the same float32 at the top-k boundary.
				raw[i] = float32(rng.IntN(5)-2) * 10000
			}
		}
		if trial%4 == 0 {
			raw[12], raw[999] = float32(math.Inf(-1)), float32(math.Inf(1))
		}
		if trial == 39 {
			raw[997] = float32(math.NaN())
		}
		capped := slices.Clone(raw)
		model.Softcap(capped, .196116135, 20)
		for _, k := range []int{1, 2, 20, 64, 128} {
			r := Request{Temperature: .78, TopK: k, TopP: .95, MinP: .002}
			got := filterLogits(nil, raw, r, transform)
			want := filterLogits(nil, capped, r, nil)
			if !slices.Equal(got, want) {
				t.Fatalf("trial %d, k=%d, top-k differs from full softcap", trial, k)
			}
		}
	}
}

func TestCappedSampling(t *testing.T) {
	var e, reference Engine
	e.cfg.Muse = &muse.Config{Multiplier: .196116135, Cap: 20}
	rng := rand.New(rand.NewPCG(8, 9))
	for _, penalty := range []float64{0, 1.5, -1} {
		for _, k := range []int{0, 1, 64, 129} {
			r := Request{Seed: 43, Temperature: 1, TopK: k, TopP: .95, PresencePenalty: penalty}
			draw, want := e.sampler(r), reference.sampler(r)
			for i := 0; i < 32; i++ {
				row := make([]float32, 512)
				for j := range row {
					row[j] = float32(rng.NormFloat64() * 12)
				}
				capped := slices.Clone(row)
				e.cfg.Muse.Softcap(capped)
				if draw(row) != want(capped) {
					t.Fatalf("draw %d differs for k=%d penalty=%g", i, k, penalty)
				}
			}
		}
	}
}

func TestFilteredSampling(t *testing.T) {
	// The relative masses in order are 1, 1/2, 1/4, 1/4.
	logits := []float32{-2 * math.Ln2, -math.Ln2, 0, -2 * math.Ln2}
	for _, tc := range []struct {
		k    int
		p, m float64
		ids  []int
	}{
		{3, 1, 0, []int{2, 1, 0}},
		{3, .85, 0, []int{2, 1}},
		{0, .8, 0, []int{2, 1, 0}},
		{0, 1, .4, []int{2, 1}},
		{0, .01, .4, []int{2}},
		{1000, 0, 0, []int{2, 1, 0, 3}},
	} {
		list := filterLogits(nil, logits, Request{Temperature: 1, TopK: tc.k, TopP: tc.p, MinP: tc.m}, nil)
		var got []int
		for _, c := range list {
			got = append(got, c.id)
		}
		if !slices.Equal(got, tc.ids) {
			t.Fatalf("%+v: got %v", tc, got)
		}
	}
	e := &Engine{}
	penalized := e.sampler(Request{PresencePenalty: 1.5})
	for i, want := range []int{0, 1, 0, 0} {
		if got := penalized([]float32{1, 0}); got != want {
			t.Fatalf("draw %d: got %d want %d", i, got, want)
		}
	}
	for _, r := range []Request{{Temperature: 1, TopK: 1}, {Temperature: .25, MinP: .2}, {Temperature: 1, TopP: .1}} {
		draw := e.sampler(r)
		for range 32 {
			if got := draw(slices.Clone(logits)); got != 2 {
				t.Fatal(got)
			}
		}
		for _, v := range []float64{math.Inf(1), math.NaN()} {
			if got := draw([]float32{0, float32(v)}); got != -1 {
				t.Fatal("accepted invalid logit", v)
			}
		}
		if got := draw([]float32{float32(math.Inf(-1))}); got != -1 {
			t.Fatal("accepted empty distribution")
		}
	}
}

func TestSamplingSettings(t *testing.T) {
	e := fixture(t, Options{})
	for _, r := range []Request{
		{Temperature: math.NaN()}, {TopP: math.NaN()}, {TopK: -1}, {MinP: -1}, {TopP: 1.01}, {MinP: 1.001}, {PresencePenalty: 2.1}, {ReasoningEffort: "invalid"}, {Temperature: .7, ModelSampling: true},
	} {
		r.Prompt = "X"
		if _, _, err := collect(e, r); !errors.Is(err, ErrInvalidRequest) {
			t.Fatal(r, err)
		}
	}
	for _, tc := range []struct {
		dir, effort, marker string
		temp, p, penalty    float64
		k                   int
	}{
		{qFixture(t), "off", "effort is set to off.", .7, .8, 1.5, 20},
		{qFixture(t), "low", "effort is set to low.", 1, .95, 0, 20},
		{qFixture(t), "xhigh", "effort is set to xhigh.", 1, .95, 0, 20},
		{museFixture(t), "medium", "strength: 32.", 1, .95, 0, 64},
		{museFixture(t), "xhigh", "strength: 512.", 1, .95, 0, 64},
		{inklingFixture(t), "minimal", "effort level: 0.1", 1, 0, 0, 0},
		{inklingFixture(t), "max", "effort level: 0.99", 1, 0, 0, 0},
	} {
		e, err := Open(tc.dir, Options{})
		if err != nil {
			t.Fatal(err)
		}
		req := Request{Messages: []Message{{Role: "user", Text: "Hello"}}, ReasoningEffort: tc.effort, Cache: CacheControl{Explicit: true, ThroughMessage: 1}}
		ids, err := e.encode(req)
		if err != nil {
			t.Fatal(err)
		}
		through, err := e.breakpoint(req, ids)
		if err != nil {
			t.Fatal(err)
		}
		var s strings.Builder
		for _, id := range ids[:through] {
			s.WriteString(e.tok.Piece(id))
		}
		if !strings.Contains(s.String(), tc.marker) || !strings.Contains(s.String(), "Hello") {
			t.Fatalf("missing effort in cache prefix %q", s.String())
		}
		r := e.samplingDefaults(req)
		if r.TopK != tc.k || r.TopP != tc.p || r.Temperature != tc.temp || r.PresencePenalty != tc.penalty {
			t.Fatalf("%+v", r)
		}
		e.Close()
	}
	m := Engine{cfg: config{M5: &mistral.Config{}}}
	if s := m.samplingDefaults(Request{}); s.MinP != .005 || s.Temperature != 1 {
		t.Fatal(s)
	}
}

func TestFilteredVerification(t *testing.T) {
	req := Request{Prompt: "X", MaxTokens: 87, ModelSampling: true, Seed: 53}
	var want string
	for _, width := range []int{0, 1, 2, 7} {
		e, p := scripted(t, width)
		p.wrong, p.random = 1, true
		for i := range 2 {
			text, end, err := collect(e, req)
			if err != nil {
				t.Fatal(err)
			}
			if width == 0 && i == 0 {
				want = text
			}
			if text != want || end.OutputTokens != req.MaxTokens || end.CachedTokens != i {
				t.Fatalf("width %d, retry %d: %q vs %q, %+v", width, i, text, want, end)
			}
		}
	}
}

func TestGPUGenerationSampling(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("run task test-gpu")
	}
	for _, dir := range []string{qFixture(t), museFixture(t), gemmaFixture(t, true, false), inklingFixture(t)} {
		e, err := Open(dir, Options{Backend: backend, GPUSampling: true, KVBits: 4})
		if err != nil {
			t.Fatal(err)
		}
		t.Run(e.cfg.Type, func(t *testing.T) {
			defer e.Close()
			for _, r := range []Request{
				{}, {Temperature: 1, TopK: 3, TopP: .94, PresencePenalty: .7, MinP: .1, Seed: 98},
				{Temperature: .7, TopK: 64, TopP: .9, Seed: 31}, {ModelSampling: true, Seed: 32},
				{Temperature: .9, Seed: 11}, {Temperature: 1, MinP: .005, PresencePenalty: 1, Seed: 41},
				{Temperature: .9, TopP: .97, Seed: 22}, {Temperature: .8, TopK: 130, Seed: 34},
			} {
				r.Prompt = "A few words about tests"
				r.MaxTokens = 10
				run := func(enabled bool) []int {
					e.gpuSampling = enabled
					// Some fixtures contain projection rows without tokenizer
					// entries. Compare the raw model choices before detokenizing.
					ctx := context.Background()
					e.resetPrefix()
					scores, err := e.advance(ctx, e.tok.Encode(r.Prompt), true)
					if err != nil {
						t.Fatal(err)
					}
					draw, pick := e.decodingSampler(r, nil)
					if want := enabled && (r.TopK > 0 && r.TopK <= 128 || r.TopK == 0 && r.TopP == 0); (pick != nil) != want {
						t.Fatalf("request %+v, expected device=%t", r, want)
					}
					ids := []int{draw(scores)}
					for len(ids) < r.MaxTokens {
						last := ids[len(ids)-1]
						var next int
						if pick != nil {
							next, err = pick(ctx, last)
						} else {
							scores, err = e.advance(ctx, []int{last}, false)
							if err == nil {
								next = draw(scores)
							}
						}
						if err != nil {
							t.Fatal(err)
						}
						if next < 0 {
							t.Fatal("invalid sampled token")
						}
						ids = append(ids, next)
					}
					return ids
				}
				want := run(false)
				for range 2 {
					if got := run(true); !slices.Equal(got, want) {
						t.Fatalf("sample %+v: %v vs host %v", r, got, want)
					}
				}
			}
		})
	}
}

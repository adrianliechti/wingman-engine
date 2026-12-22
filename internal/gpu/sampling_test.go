//go:build cgo && (darwin || (linux && cuda)) && !kerneltest

package gpu

import (
	"context"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/graph"
)

func TestGPUTokenSelection(t *testing.T) {
	if os.Getenv("WINGMAN_TEST_GPU") != Backend {
		t.Skip("run task test-gpu")
	}
	ctx := context.Background()
	// Exercise the sampler after a deliberately skipped operation, with
	// the final projection buffer filled directly by the test.
	const vocab = 131077
	p := &graph.Program{Config: graph.Config{Vocab: vocab}}
	p.Op("embed4", p.Alloc(vocab), nil, nil, nil, 1, vocab, 0, 0).MinPosition = math.MaxUint32
	r, err := New(p, Options{Backend: Backend, Context: 128, GPUSampling: true})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	b := r.(*Executor)
	g := Device{ctx: ctx, device: b.device}
	buf := deviceBuffer{b.commands[0].out, vocab * 4}
	x := make([]float32, vocab)
	pick := func(prev int, draw graph.Sampling, want int) {
		t.Helper()
		if err := g.upload(&buf, x); err != nil {
			t.Fatal(err)
		}
		got, err := b.pick(ctx, b.commands, prev, 1, len(x), true, draw)
		if err != nil || got != want {
			t.Fatalf("device draw %+v picked %d, want %d, err %v", draw, got, want, err)
		}
	}
	greedy := graph.Sampling{TopK: 1}
	full := graph.Sampling{Temperature: 1, Uniform: .5}
	pick(0, greedy, 0)
	pick(0, full, vocab/2)
	x[vocab-1], x[65536], x[5000] = 3, 3, 2
	pick(0, greedy, 65536)
	x[254] = float32(math.Inf(1))
	pick(1, greedy, -1)
	x[254] = float32(math.NaN())
	pick(1, greedy, -1)
	pick(1, full, -1)
	for i := range x {
		x[i] = float32(math.Inf(-1))
	}
	pick(1, greedy, -1)
	pick(1, full, -1)
	x[vocab-1] = 10
	pick(1, full, vocab-1)
	x[vocab-1] = float32(math.Inf(-1))
	// On Metal, a uniform very close to one may round to one. The last
	// nonempty tile can precede thousands of masked tokens.
	x[0], x[256] = 0, 0
	pick(1, graph.Sampling{Temperature: 1, Uniform: math.Nextafter(1, 0)}, 256)
	x[256] = float32(math.Inf(-1))
	x[0], x[100], x[5000] = .3, .6, .7
	d := graph.Sampling{TopK: 1, Reset: true, Penalty: 1}
	pick(5000, d, 100)
	d.Reset = false
	pick(100, d, 0)
	d.Reset = true
	pick(100, d, 5000)
	// Equal scores straddle a non-power-of-two shortlist and partial tile.
	clear(x)
	for _, k := range []int{2, 3, 20, 32, 64, 127, 128} {
		pick(0, graph.Sampling{TopK: k, Temperature: 1, Uniform: .9999}, k-1)
	}
	x[10], x[vocab-1] = 100, 101
	pick(1, graph.Sampling{TopK: 1, Cap: 2, Scale: .5}, 10)
	rng := rand.New(rand.NewPCG(1234, 5678))
	order := make([]int, vocab)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
		order[i] = i
	}
	slices.SortFunc(order, func(a, b int) int {
		if x[a] == x[b] {
			return a - b
		}
		if x[a] > x[b] {
			return -1
		}
		return 1
	})
	for _, k := range []int{3, 20, 64, 128} {
		for _, v := range []float64{0, .23, .53, .75, .999} {
			p := graph.Sampling{TopK: k, Temperature: .625, MinP: .15, TopP: .8, Uniform: v}
			var mass []float64
			var total float64
			for _, id := range order[:k] {
				a := math.Exp((float64(x[id]) - float64(x[order[0]])) / p.Temperature)
				if a < p.MinP {
					break
				}
				total += a
				mass = append(mass, total)
			}
			for _, c := range mass {
				if c >= total*p.TopP {
					total = c
					break
				}
			}
			for i, c := range mass {
				if c > total*v {
					pick(0, p, order[i])
					break
				}
			}
		}
	}
	// Without a shortlist, visit the full distribution in token order.
	// Check both sides of tile boundaries and a partial final tile.
	for _, minP := range []float64{0, .005, .1, 1} {
		full.MinP, full.Temperature = minP, .75
		high := x[order[0]]
		weights := make([]float64, len(x))
		var total float64
		for id, score := range x {
			if float64(score-high) >= full.Temperature*math.Log(minP) {
				weights[id] = float64(float32(math.Exp(float64(score-high) / full.Temperature)))
				total += weights[id]
			}
		}
		for _, u := range []float64{0, .121, .355, .5, .649, .994, .99999} {
			full.Uniform = u
			mark := u * total
			for id, weight := range weights {
				if mark -= weight; mark < 0 {
					pick(1, full, id)
					break
				}
			}
		}
	}
}

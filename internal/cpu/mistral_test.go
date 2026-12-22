package cpu

import (
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/graph"
)

// The routing scores are signed. A negative cutoff with an exact tie
// selects the earliest matching key, even if it is outside the last window.
func TestMistralSparseAttention(t *testing.T) {
	p := &graph.Program{}
	x, keys, weights := p.Alloc(4), p.Alloc(12), p.Alloc(2)
	scores, selected := p.Alloc(6), p.Alloc(3)
	r := &Executor{p: p, values: map[*graph.Buffer][]float32{
		x:       {1, 0, 0, 1},
		keys:    {1, -4, 6, 0, -1, 2, 3, 0, 2, 0, 1, 0},
		weights: {-1, 2}, scores: make([]float32, 6), selected: make([]float32, 3),
	}}
	r.step(*p.Op("m_index", scores, x, keys, weights, 1, 2, 3, 2), 0, 5)
	if got := r.values[scores]; !slices.Equal(got, []float32{-1, -6, 4, -3, -2, -1}) {
		t.Fatal("wrong signed index scores", got)
	}
	choose := p.Op("m_select", selected, scores, nil, nil, 1, 6, 3, 0)
	r.step(*choose, 0, 5)
	if got := r.values[selected]; !slices.Equal(got, []float32{0, 2, 5}) {
		t.Fatal("wrong top three", got)
	}
	// Make the last key tie with key four at the cutoff.
	r.values[scores][5] = -2
	r.step(*choose, 0, 5)
	if got := r.values[selected]; !slices.Equal(got, []float32{0, 2, 4}) {
		t.Fatal("unstable tie", got)
	}
	query, result, values := p.Alloc(1), p.Alloc(1), p.Alloc(6)
	r.values[query], r.values[result], r.values[values] = []float32{1}, make([]float32, 1), []float32{2, 13, 2, 16, 2, 19}
	for _, step := range []*graph.Step{
		p.Op("score", scores, query, values, selected, 1, 1, 1, 1),
		p.Op("softmax", scores, scores, nil, nil, 1, 1, 0, 0),
		p.Op("mix", result, scores, values, selected, 1, 1, 1, 1),
	} {
		step.Window, step.Indirect = 3, step.W != nil
		r.step(*step, 0, 5)
	}
	if got := r.values[result][0]; got != 2 || r.values[scores][0] != float32(1.0/3) {
		t.Fatalf("indirect attention got %v from %v", got, r.values[scores][:3])
	}
}

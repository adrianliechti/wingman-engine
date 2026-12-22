package cpu

import (
	"math"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/graph"
)

// Qwen4 selects a sigmoid output gate for the recurrent layer. At a zero
// gate input it must retain half the normalized value, unlike SiLU.
func TestLinearAttentionGate(t *testing.T) {
	x, z, scale, out := new(graph.Buffer), new(graph.Buffer), new(graph.Buffer), new(graph.Buffer)
	b := Executor{p: &graph.Program{Config: graph.Config{Epsilon: 1e-6}}, values: map[*graph.Buffer][]float32{
		x: {1, -1}, z: {0, 0}, scale: {2, 3}, out: make([]float32, 2),
	}}
	b.step(graph.Step{Kind: "gated_rms", Dst: out, X: x, Y: z, W: scale, Width: 2, Groups: 1}, 0, 0)
	for i, want := range []float64{1, -1.5} {
		if diff := math.Abs(float64(b.values[out][i]) - want); !(diff < 1e-5) {
			t.Fatalf("output %v", b.values[out])
		}
	}
}

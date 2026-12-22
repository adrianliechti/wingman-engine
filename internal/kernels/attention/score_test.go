package attention

import (
	"math"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/kernels/kv"
)

func TestCachedAttention(t *testing.T) {
	// Two pairs of query heads share two KV heads. Each key has just one
	// active channel, so we can compute the result directly from its row.
	const dim, stride = 32, 64
	data := make([]float32, 5*stride)
	for row := range 5 {
		for h := range 2 {
			data[row*stride+h*dim] = float32(2*row + h + 1)
		}
	}
	q := make([]float32, 4*dim)
	for h := range 4 {
		q[h*dim] = float32(h + 1)
	}
	for _, bits := range []int{0, 4, 8} {
		rows := data
		if bits > 0 {
			rows = make([]float32, len(data)/32*(bits+1))
			kv.Pack(rows, data, bits)
		}
		for _, tc := range []struct {
			name         string
			first, slots int
			indirect     bool
			selection    []float32
			wantRows     []int
		}{
			{"wrapped", 4, 3, false, nil, []int{1, 2, 0}},
			{"masked", 2, 3, false, []float32{1, 0}, []int{2, 0}},
			{"dense prefix", 0, 0, true, nil, []int{0, 1, 2}},
			{"selected", 2, 0, true, []float32{0, 2, 4}, []int{0, 2, 4}},
		} {
			c := Cache{Dim: dim, Stride: stride, HeadsPerKV: 2, First: tc.first, Count: 3, Slots: tc.slots, Bits: bits, Indirect: tc.indirect}
			scores := make([]float32, 4*c.Count)
			c.Score(scores, q, rows, tc.selection)
			Softmax(scores, scores, c.Count)
			got := make([]float32, len(q))
			c.Mix(got, scores, rows, tc.selection)
			for h := range 4 {
				var sum, weighted float64
				for _, row := range tc.wantRows {
					v := float64(data[row*stride+h/2*dim])
					w := math.Exp(float64(h+1) * v / math.Sqrt(dim))
					weighted += v * w
					sum += w
				}
				want := weighted / sum
				head := got[h*dim:][:dim]
				var zeros [dim - 1]float32
				if diff := math.Abs(float64(head[0]) - want); !(diff < 2e-6) || !slices.Equal(head[1:], zeros[:]) {
					t.Fatalf("%s, bits %d head %d = %v, want %g in first channel", tc.name, bits, h, head, want)
				}
			}
		}
	}
}

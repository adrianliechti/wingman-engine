package attention

import (
	"math"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

// RoPE rotates pairs of channels split across the two halves of a head.
// With multiple position axes the pairs cycle through time, height and width.
func RoPE(head []float32, half, pairs, pos int, theta float64, axes [][3]uint32) {
	for j := range pairs {
		coordinate := pos
		if axes != nil {
			coordinate = int(axes[pos][j%3])
		}
		sn, cs := math.Sincos(float64(coordinate) * math.Pow(theta, -float64(j)/float64(half)))
		u, v := head[j], head[j+half]
		head[j], head[j+half] = u*float32(cs)-v*float32(sn), u*float32(sn)+v*float32(cs)
	}
}

// RoPEBatch rotates contiguous query and key rows starting at pos.
// All heads share the same set of frequencies for the duration of the batch.
func RoPEBatch(q, k []float32, heads, kvHeads, d, pos int, theta float64) {
	freq := make([]float64, d/2)
	for i := range freq {
		freq[i] = math.Pow(theta, -2*float64(i)/float64(d))
	}
	dense.Parallel(len(q)/(heads*d), heads*d, func(i int) {
		qr := q[i*heads*d:][:heads*d]
		kr := k[i*kvHeads*d:][:kvHeads*d]
		for j, f := range freq {
			s, c := math.Sincos(float64(pos+i) * f)
			sn, cs := float32(s), float32(c)
			for _, row := range [][]float32{qr, kr} {
				for a := j; a < len(row); a += d {
					z := a + d/2
					row[a], row[z] = row[a]*cs-row[z]*sn, row[a]*sn+row[z]*cs
				}
			}
		}
	})
}

// Rotate applies RoPE to raw multi-head projections. Mistral's original
// checkpoints pair adjacent channels, Transformers pairs split halves.
func Rotate(row []float32, dim, pos int, theta float64, adjacent bool) {
	for j := range dim / 2 {
		s, c := math.Sincos(float64(pos) * math.Pow(theta, -2*float64(j)/float64(dim)))
		sn, cs := float32(s), float32(c)
		a, b := j, j+dim/2
		if adjacent {
			a, b = j*2, j*2+1
		}
		for ; a < len(row); a, b = a+dim, b+dim {
			row[a], row[b] = row[a]*cs-row[b]*sn, row[a]*sn+row[b]*cs
		}
	}
}

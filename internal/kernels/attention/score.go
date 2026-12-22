package attention

import (
	"math"

	"github.com/adrianliechti/wingman-engine/internal/kernels/kv"
)

// Cache describes one query's visible rows and the underlying KV layout.
// Stride counts unpacked channels. A zero slot count means linear storage.
type Cache struct {
	Dim, Stride, HeadsPerKV   int
	First, Count, Slots, Bits int
	Indirect                  bool
}

// Before the sparse cutoff all keys are visible in their original order.
// After it the indexer supplies absolute positions in chronological order.
func (c Cache) slot(i int, selection []float32) int {
	key := c.First + i
	if c.Indirect && c.First > 0 {
		key = int(selection[i])
	}
	return kv.Slot(key, c.Slots)
}

// Score writes one row per query head. Selection is either a mask over
// four-key blocks, a list of key positions for indirect attention, or nil.
func (c Cache) Score(dst, q, keys, selection []float32) {
	scale := float32(1 / math.Sqrt(float64(c.Dim)))
	for h := range len(dst) / c.Count {
		for i := range c.Count {
			if !c.Indirect && selection != nil && selection[(c.First+i)/4] == 0 {
				dst[h*c.Count+i] = -math.MaxFloat32
				continue
			}
			base := c.slot(i, selection)*c.Stride + h/c.HeadsPerKV*c.Dim
			var sum float32
			for j := range c.Dim {
				sum += q[h*c.Dim+j] * kv.Value(keys, base+j, c.Bits)
			}
			dst[h*c.Count+i] = sum * scale
		}
	}
}

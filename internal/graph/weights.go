package graph

import (
	"fmt"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
)

// WeightOptions controls how the two executors load a program's tensors.
type WeightOptions struct {
	Bits, ExpertBits, ExpertGroupSize int
	CacheDir                          string
	Mapped                            bool
}

// Tensor applies packing and vector layout overrides to a buffer.
func (o WeightOptions) Tensor(b *Buffer) checkpoint.Tensor {
	t := b.Tensor
	t.Q4Group64 = b.Expert && o.ExpertGroupSize == 64
	if b.Vector {
		t.Shape = []int{b.N}
	}
	return t
}

// Load returns either a matrix or the expanded values of a vector.
func (o WeightOptions) Load(b *Buffer) (*checkpoint.Weight, []float32, error) {
	if b.Packed != nil {
		w, err := b.Packed.Load()
		return w, nil, err
	}
	t := o.Tensor(b)
	load := t.LoadCPU
	if o.Mapped {
		load = t.LoadMapped
	}
	bits := b.Bits(o.Bits, o.ExpertBits)
	if b.CalibrationBits != 0 {
		if w := t.MapCached(bits, o.CacheDir); w != nil {
			return w, nil, nil
		}
		o.CacheDir = ""
	}
	w, err := load(bits, o.CacheDir)
	if err != nil {
		return nil, nil, fmt.Errorf("%s: %w", b.Name, err)
	}
	if b.Vector {
		v := make([]float32, b.N)
		w.Row(v, 0)
		return nil, v, nil
	}
	return w, nil, nil
}

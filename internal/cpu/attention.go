package cpu

import (
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/kernels/attention"
	"github.com/adrianliechti/wingman-engine/internal/kernels/kv"
	"github.com/adrianliechti/wingman-engine/internal/kernels/normalization"
)

// rope binds the graph's head layout to normalization and rotary embedding.
// Some steps only normalize, and pooled keys use the start of the block.
func (b *Executor) rope(op graph.Step, pos int, eps float32, dst, x, gain []float32) {
	d, layout := op.Width, op.Aux
	stride, offset := d, kv.Slot(pos, op.Slots)*op.Stride
	if layout >= graph.RopeSplit {
		row := dst[offset:][:d*op.Groups]
		copy(row, x)
		if layout != graph.StoreValue {
			attention.Rotate(row, d, pos, b.p.Config.Theta, layout == graph.RopeAdjacent)
		}
		return
	}
	half := b.p.Config.Dim / 8
	rms := normalization.RMS{Epsilon: eps, Centered: layout < 5}
	switch layout {
	case 2: // interleaved query and gate
		stride *= 2
	case 4: // one pooled key per four tokens
		offset, pos = pos/4*op.Stride, pos/4*4
	case 5, 6: // unweighted, with or without rotation
		gain = nil
	}
	if layout >= 5 {
		half = d / 2
		rms.QueryScale = op.QueryScale
	}
	pairs := half
	if layout == 8 {
		pairs /= 4
	}
	theta := op.Theta
	if theta == 0 {
		theta = b.p.Config.Theta
	}
	for h := range op.Groups {
		out := dst[offset+h*d:][:d]
		rms.Row(out, x[h*stride:][:d], gain)
		if layout != 6 {
			attention.RoPE(out, half, pairs, pos, theta, b.positions)
		}
	}
}

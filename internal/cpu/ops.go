package cpu

import (
	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/kernels/activation"
	"github.com/adrianliechti/wingman-engine/internal/kernels/attention"
	"github.com/adrianliechti/wingman-engine/internal/kernels/convolution"
	"github.com/adrianliechti/wingman-engine/internal/kernels/embedding"
	"github.com/adrianliechti/wingman-engine/internal/kernels/experts"
	"github.com/adrianliechti/wingman-engine/internal/kernels/kv"
	"github.com/adrianliechti/wingman-engine/internal/kernels/normalization"
	"github.com/adrianliechti/wingman-engine/internal/kernels/projection"
	"github.com/adrianliechti/wingman-engine/internal/kernels/recurrent"
	"github.com/adrianliechti/wingman-engine/internal/kernels/residual"
)

func (b *Executor) step(op graph.Step, id, pos int) {
	if pos < op.MinPosition {
		return
	}
	values := b.values
	dst, x, y, vec := values[op.Dst], values[op.X], values[op.Y], values[op.W]
	w := b.weights[op.W]
	n, d, s, a := op.Groups, op.Width, op.Stride, op.Aux
	eps := b.p.Config.Epsilon
	if op.Epsilon != 0 {
		eps = op.Epsilon
	}
	count := pos + 1
	if op.Window > 0 {
		count = min(count, op.Window)
	}
	switch op.Kind {
	case "ik_push", "ik_join", "ik_depth", "ik_control", "ik_conv", "ik_clip", "ik_softmax":
		b.inkling(op, pos)
	case "embed4":
		for j := range n {
			row := dst[j*d:][:d]
			if y != nil && id >= a {
				copy(row, y[(id-a)*d:])
			} else {
				w.Row(row, id)
			}
			if op.QueryScale != 0 {
				for i := range row {
					row[i] *= op.QueryScale
				}
			}
		}
	case "project":
		offset := kv.Slot(pos, op.Slots) * s
		if w.Native != nil {
			dense.Multiply(dst[offset:offset+n], x, w.Native, 1, n, d)
			break
		}
		b.parallel(n, d, func(lo, hi int, row []float32) {
			projection.Dense(dst[offset+lo:offset+hi], x, w, lo, row)
		})
	case "slice_bias":
		projection.SliceBias(dst[pos*s:][:d], x, y, a)
	case "gelu":
		residual.Add(dst[:d], x, y, 0, 1)
		activation.GELU(dst[:d], op.GELU)
	case "rope4":
		b.rope(op, pos, eps, dst, x, y)
	case "rms", "gated_rms", "l2":
		offset := kv.Slot(pos, op.Slots) * s
		rms := normalization.RMS{Epsilon: eps, Centered: a == graph.RMSCentered}
		if a == graph.RMSPlain {
			rms.QueryScale = op.QueryScale
		}
		for h := range n {
			in, out := x[h*d:][:d], dst[offset+h*d:][:d]
			switch op.Kind {
			case "l2":
				normalization.L2(out, in)
			case "gated_rms":
				normalization.GatedRMS(out, in, vec, y[h*d:], eps)
			case "rms":
				var gain []float32
				if a == graph.RMSCentered || a == graph.RMSPlain {
					gain = y[h*d:][:d]
				}
				rms.Row(out, in, gain)
			}
		}
	case "silu":
		for i := range d {
			dst[i] = activation.SiLU(x[i] / float32(s))
		}
	case "mix_streams":
		residual.MixStreams(dst[:d], x, y, s)
	case "inject":
		residual.Inject(dst, x[:d], y[:n], s)
	case "ple":
		embedding.PLE(dst[:n*d], x, y, vec[:d])
	case "conv":
		convolution.Causal(dst[:d], dst[d:], x[:d], y, pos, s)
	case "decay":
		recurrent.Decay(dst[:d], x, y, vec)
	case "delta", "m_gdp":
		history := dst[n:][:n*d]
		if pos == 0 {
			clear(history)
		}
		if op.Kind == "delta" {
			recurrent.Delta(dst[:n], history, x, y, vec, d, s, a)
		} else {
			recurrent.GDP(dst[:n], history, x, y, vec, d, s, a)
		}
	case "pool":
		// State() checkpoints the suffix. Keep the partial sum there,
		// separate from the activation consumed by the next operation.
		for j := range d {
			if pos%4 == 0 {
				dst[d+j] = 0
			}
			dst[d+j] += x[s+j] * 0.25
			dst[j] = dst[d+j]
		}
	case "index_score":
		if complete := (pos + 1) / 4; complete > s {
			attention.IndexScore(dst[:complete], x, y, nil, a, d)
		}
	case "m_norm":
		normalization.Row(dst[pos*s:], x[:d], y, vec, eps)
	case "m_index":
		if count > s {
			attention.IndexScore(dst[:count], x, y, vec, a, d)
		}
	case "m_select":
		if count > s {
			attention.SelectKeys(dst[:s], x[:count])
		}
	case "select_blocks":
		attention.SelectBlocks(dst, x[:(pos+1)/4], s)
	case "pack_kv":
		kv.Pack(dst[kv.Slot(pos, op.Slots)*s/32*(op.KVBits+1):], x[:s], op.KVBits)
	case "score", "mix":
		cache := attention.Cache{
			Dim: d, Stride: s, HeadsPerKV: a, First: pos + 1 - count, Count: count,
			Slots: op.Slots, Bits: op.KVBits, Indirect: op.Indirect,
		}
		if op.Kind == "score" {
			cache.Score(dst[:n*count], x, y, vec)
		} else {
			cache.Mix(dst[:n], x, y, vec)
		}
	case "softmax":
		attention.Softmax(dst, x[:n*count], count)
	case "gate4":
		activation.HeadGate(dst[:n*d], x, y, d, a != 1)
	case "m_read":
		residual.MistralRead(dst[:d], x, y[:s])
	case "m_write":
		residual.MistralWrite(dst, x[:d], y[:n], vec)
	case "m_sqrelu":
		for i := range d {
			dst[i] = activation.SquaredReLU(x[i])
		}
	case "m_qkv":
		copy(dst, x[:d])
		copy(dst[d:], y[:s])
		copy(dst[d+s:], vec[:a])
	case "route":
		experts.Route(dst[:2*s], x[:d], y)
	case "m_route":
		experts.MistralRoute(dst[:2*s], x[:d], y, op.QueryScale)
	case "expert_in":
		b.parallel(n, d, func(lo, hi int, row []float32) {
			experts.ProjectIn(dst[lo:hi], x, y, w, lo, s, op.GELU, row)
		})
	case "expert_out":
		b.parallel(n, d, func(lo, hi int, row []float32) {
			experts.ProjectOut(dst[lo:hi], x, y[:2*a], w, lo, s, row)
		})
	case "geglu":
		for i := range d {
			dst[i] = activation.TanhGELU(x[i]) * y[i]
		}
	case "gate":
		for i := range d {
			dst[i] = activation.SiLU(x[i]) * y[i]
		}
	case "shared":
		g := activation.Sigmoid(vec[0])
		for i := range d {
			dst[i] = x[i] + y[i]*g
		}
	case "add":
		scale := float32(1)
		if vec != nil {
			scale = vec[0]
		}
		residual.Add(dst[:d], x, y, s, scale)
	default:
		panic("unknown decoder op " + op.Kind)
	}
}

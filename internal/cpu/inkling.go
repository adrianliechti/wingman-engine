package cpu

import (
	"math"

	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/kernels/normalization"
)

func invSqrt(x float32) float32 { return float32(1 / math.Sqrt(float64(x))) }

func (b *Executor) inkling(op graph.Step, pos int) {
	dst, x, y, w := b.values[op.Dst], b.values[op.X], b.values[op.Y], b.values[op.W]
	d, s, a := op.Width, op.Stride, op.Aux
	rms := normalization.RMS{Epsilon: b.p.Config.Epsilon}
	norm := func(dst, x []float32) { rms.Row(dst, x[:d], nil) }
	switch op.Kind {
	case "ik_push":
		norm(dst[s*d:], x)
	case "ik_join":
		norm(dst, x)
		norm(dst[d:], y)
	case "ik_depth":
		query := y[a*d:][:d]
		var scores [9]float32
		peak := float32(-math.MaxFloat32)
		for i := range s {
			scores[i] = dense.Dot(query, x[i*d:]) * invSqrt(float32(d))
			peak = max(peak, scores[i])
		}
		var sum float32
		for i := range s {
			scores[i] = float32(math.Exp(float64(scores[i] - peak)))
			sum += scores[i]
		}
		clear(dst)
		for i := range s {
			factor := scores[i] / sum
			for j := range d {
				dst[j] += factor * x[i*d+j]
			}
		}
	case "ik_control":
		for j := range d {
			dst[j] = (1-float32(math.Tanh(float64(w[j]))))*dst[j] + float32(math.Tanh(float64(y[j])))*x[j]
		}
	case "ik_conv":
		ring := dst[d:]
		scale := invSqrt(5)
		if s > 0 {
			scale = 1.0 / 3
		}
		for i := range d {
			v := x[i]
			for lag := 0; lag < 4 && lag <= pos; lag++ {
				z := x[i]
				if lag > 0 {
					z = ring[(pos-lag)%3*d+i]
				}
				if s == 0 {
					v += z * y[i*4+3-lag]
				} else {
					v += z * (y[lag*d+i] + w[i/s*4+lag])
				}
			}
			dst[i] = v * scale
			ring[pos%3*d+i] = x[i]
		}
	case "ik_clip":
		offset := pos
		if op.Slots > 0 {
			offset %= op.Slots
		}
		for h := range op.Groups {
			row := dst[s*offset+h*d:][:d]
			in := x[h*d:][:d]
			if a == 3 {
				norm(row, in)
				continue
			}
			for j, v := range in {
				if a < 2 {
					v *= y[h*d+j]
				}
				row[j] = v
			}
			scale := min(1, op.QueryScale/(float32(math.Sqrt(float64(dense.Dot(row, row))))+1e-6))
			if a == 1 && pos >= 8192 {
				scale *= 1 + .1*float32(math.Log(float64(pos+1)/8192))
			}
			for j := range row {
				row[j] *= scale
			}
		}
	case "ik_softmax":
		n := pos + 1
		if op.Window > 0 {
			n = min(n, op.Window)
		}
		for h := range op.Groups {
			scores := dst[h*n:][:n]
			peak := y[h]
			for i := range scores {
				lag := n - 1 - i
				if lag < s {
					var bias float32
					for j := range d {
						bias += x[h*d+j] * w[j*s+lag]
					}
					scores[i] += bias
				}
				peak = max(peak, scores[i])
			}
			sum := float32(math.Exp(float64(y[h] - peak)))
			for i := range scores {
				scores[i] = float32(math.Exp(float64(scores[i] - peak)))
				sum += scores[i]
			}
			for i := range scores {
				scores[i] /= sum
			}
		}
	}
}

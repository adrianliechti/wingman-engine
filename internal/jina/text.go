package jina

import (
	"math"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

const batchSize = 2048

func (r *run) tokens(ids []int) ([]float32, error) {
	if err := r.ctx.Err(); err != nil {
		return nil, err
	}
	x, err := r.embedding.ReadRows(ids)
	if err != nil {
		return nil, err
	}
	if r.task != nil {
		h := r.Hidden
		special := r.read(r.task.tokens)
		if r.err != nil {
			return nil, r.err
		}
		for i, id := range ids {
			if j := slices.Index(r.cfg.Special, id); j >= 0 {
				copy(x[i*h:][:h], special[j*h:])
			}
		}
	}
	return x, nil
}

func rotate(q, k []float32, b block, heads, pos int) {
	d := b.dim
	freq := make([]float64, d/2)
	for i := range freq {
		freq[i] = math.Pow(b.theta, -2*float64(i)/float64(d))
	}
	dense.Parallel(len(q)/(heads*d), heads*d, func(i int) {
		qr := q[i*heads*d:][:heads*d]
		kr := k[i*b.kvHeads*d:][:b.kvHeads*d]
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

type history struct{ k, v []float32 }

func (r *run) attention(x []float32, b block, lengths []int, pos int, past *history) []float32 {
	t := r.cfg.Text
	q, k := r.linear(x, b.q, t.Hidden), r.linear(x, b.k, t.Hidden)
	if r.err != nil {
		return nil
	}
	v := r.linear(x, b.v, t.Hidden)
	if r.err != nil {
		return nil
	}
	r.rms(q, q, b.qNorm)
	r.rms(k, k, b.kNorm)
	scale := float32(1 / math.Sqrt(float64(b.dim)))
	stride := b.kvHeads * b.dim
	query := q
	for _, n := range lengths {
		if r.err != nil {
			return nil
		}
		qr, kr, vr := query[:n*t.Heads*b.dim], k[:n*stride], v[:n*stride]
		rotate(qr, kr, b, t.Heads, pos)
		if past != nil {
			past.k, past.v = append(past.k, kr...), append(past.v, vr...)
			kr, vr = past.k, past.v
		}
		if r.Device != nil {
			r.err = r.Device.Causal(qr, kr, vr, t.Heads, b.kvHeads, b.dim, b.window, scale)
		} else {
			dense.GroupedAttention(r.ctx, qr, kr, vr, t.Heads, b.kvHeads, b.dim, b.window, scale, true)
			r.err = r.ctx.Err()
		}
		if past != nil && b.window > 0 {
			keep := min(len(kr), (b.window-1)*stride)
			past.k = past.k[:copy(past.k, kr[len(kr)-keep:])]
			past.v = past.v[:copy(past.v, vr[len(vr)-keep:])]
		}
		query, k, v = query[len(qr):], k[n*stride:], v[n*stride:]
	}
	return r.linear(q, b.o, t.Heads*b.dim)
}

// forward packs short sequences for projection but resets attention and
// positions at every boundary. Long sequences use bounded activation tiles
// and retain just one layer's K/V at a time.
func (r *run) forward(x []float32, lengths []int) error {
	t := r.cfg.Text
	rows := len(x) / t.Hidden
	buf := make([]float32, min(rows, batchSize)*t.Hidden)
	for _, b := range r.layers {
		var past *history
		if rows > batchSize {
			size := rows
			if b.window > 0 {
				size = min(size, b.window+batchSize)
			}
			size *= b.kvHeads * b.dim
			past = &history{make([]float32, 0, size), make([]float32, 0, size)}
		}
		for pos := 0; pos < rows; pos += batchSize {
			if err := r.ctx.Err(); err != nil {
				return err
			}
			n := min(rows-pos, batchSize)
			state := x[pos*t.Hidden:][:n*t.Hidden]
			normalized := buf[:len(state)]
			r.rms(normalized, state, b.inputNorm)
			segments := lengths
			if past != nil {
				segments = []int{n}
			}
			y := r.attention(normalized, b, segments, pos, past)
			if r.err != nil {
				return r.err
			}

			add(state, y)
			r.rms(normalized, state, b.postNorm)
			r.Gated(y, normalized, b.gate, b.up, b.down, t.Hidden, t.MLP, false)
			add(state, y)
			if r.err != nil {
				return r.err
			}
		}
	}
	r.rms(x, x, r.norm)
	return r.err
}

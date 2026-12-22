// Package attention implements attention over contiguous or cached keys.
package attention

import (
	"context"
	"math"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

// Grouped replaces row-major queries with attention over grouped
// keys and values. The last query corresponds to the last key. A non-causal
// group can see all later keys in its block (a single Gemma image).
func Grouped(ctx context.Context, q, k, v []float32, heads, kvHeads, dim, window int, scale float32, causal bool) {
	const queryTile, keyTile = 64, 2048
	rows, keys := len(q)/(heads*dim), len(k)/(kvHeads*dim)
	group := heads / kvHeads
	maxQueries, maxKeys := min(rows, queryTile)*group, min(keys, keyTile)
	if window > 0 && causal {
		maxKeys = min(maxKeys, window+queryTile-1)
	}
	dense.Parallel(kvHeads, rows*keys*dim, func(kv int) {
		// Share a packed key tile and transposed values across all heads
		// in the group. Scratch space stays bounded as the cache grows.
		kh, vt := make([]float32, maxKeys*dim), make([]float32, maxKeys*dim)
		queries, mix := make([]float32, maxQueries*dim), make([]float32, maxQueries*dim)
		scores := make([]float32, maxQueries*maxKeys)
		states := make([]softmaxState, maxQueries)
		for start := 0; start < rows; start += queryTile {
			count := min(queryTile, rows-start)
			pos := keys - rows + start
			first, end := 0, keys
			if causal {
				end = pos + count
			}
			if window > 0 {
				first = max(0, pos+1-window)
			}
			query := func(i int) []float32 {
				head := kv*group + i%group
				return q[((start+i/group)*heads+head)*dim:][:dim]
			}
			m := count * group
			clear(states)
			for i := range m {
				copy(queries[i*dim:][:dim], query(i))
			}
			for from := first; from < end; from += maxKeys {
				if ctx.Err() != nil {
					return
				}
				n := min(end-from, maxKeys)
				for i := range n {
					at := ((from+i)*kvHeads + kv) * dim
					copy(kh[i*dim:][:dim], k[at:])
					for j, x := range v[at:][:dim] {
						vt[j*n+i] = x
					}
				}
				dense.Multiply(scores, queries, kh, m, n, dim)
				for i := range m {
					row := scores[i*n:][:n]
					next := pos + i/group + 1 - from
					lo, hi := 0, n
					if window > 0 {
						lo = min(n, max(0, next-window))
					}
					if causal {
						hi = min(n, max(0, next))
					}
					clear(row[:lo])
					clear(row[hi:])
					states[i].update(row[lo:hi], scale)
				}
				dense.Multiply(mix, scores, vt, m, dim, n)
				for i := range m {
					dst, src := query(i), mix[i*dim:][:dim]
					if f := states[i].carry; f != 0 {
						for j, x := range src {
							dst[j] = f*dst[j] + x
						}
					} else {
						copy(dst, src)
					}
				}
			}
		}
	})
}

// Combine softmax tiles in the same units by rescaling the running mass
// whenever a larger logit appears. carry multiplies the previous mean.
type softmaxState struct{ peak, mass, carry float32 }

func (s *softmaxState) update(row []float32, scale float32) {
	if len(row) == 0 {
		s.carry = 1
		return
	}
	peak := slices.Max(row)
	old := s.mass
	if old != 0 {
		peak = max(peak, s.peak)
		old *= float32(math.Exp(float64((s.peak - peak) * scale)))
	}
	total := old
	for i, x := range row {
		row[i] = float32(math.Exp(float64((x - peak) * scale)))
		total += row[i]
	}
	for i := range row {
		row[i] /= total
	}
	s.peak, s.mass, s.carry = peak, total, old/total
}

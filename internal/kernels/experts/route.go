// Package experts routes tokens and evaluates selected expert projections.
package experts

import "math"

// Route fills dst with pairs of expert IDs and normalized weights.
// Optional gains scale each expert after normalizing the selected logits.
func Route(dst, logits, gains []float32) {
	selectTop(dst, len(logits), func(i int) float32 { return logits[i] })
	peak := logits[int(dst[0])]
	var sum float32
	for i := 1; i < len(dst); i += 2 {
		v := float32(math.Exp(float64(logits[int(dst[i-1])] - peak)))
		dst[i] = v
		sum += v
	}
	for i := 1; i < len(dst); i += 2 {
		dst[i] /= sum
		if gains != nil {
			dst[i] *= gains[int(dst[i-1])]
		}
	}
}

// Visit candidates in ascending ID order so ties favor the earlier expert.
func selectTop(dst []float32, n int, score func(int) float32) {
	for i := 0; i < len(dst); i += 2 {
		best := -1
	candidates:
		for j := range n {
			for k := 0; k < i; k += 2 {
				if int(dst[k]) == j {
					continue candidates
				}
			}
			if best < 0 || score(j) > score(best) {
				best = j
			}
		}
		dst[i] = float32(best)
	}
}

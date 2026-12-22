// Package sampling selects tokens from model logits.
package sampling

import "math"

// Greedy returns the first maximum or -1 for empty or invalid logits.
func Greedy(logits []float32) int {
	if len(logits) == 0 {
		return -1
	}
	best := 0
	for i, x := range logits {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 1) {
			return -1
		}
		if x > logits[best] {
			best = i
		}
	}
	if math.IsInf(float64(logits[best]), -1) {
		return -1
	}
	return best
}

package model

import "math"

// SoftcapFunc returns the monotone transform for one raw projection.
// Filtering can use this on just the candidates that might enter top-k.
func SoftcapFunc(multiplier, cap float32) func(float32) float32 {
	factor := multiplier / cap
	return func(v float32) float32 {
		return cap * float32(math.Tanh(float64(v*factor)))
	}
}

// Softcap converts the output projection to sampling logits in place.
func Softcap(logits []float32, multiplier, cap float32) {
	transform := SoftcapFunc(multiplier, cap)
	for i, v := range logits {
		logits[i] = transform(v)
	}
}

// GreedyCapped returns the same first maximum as Softcap followed by argmax.
// The transform is monotone, so only a new raw maximum can win. Comparing
// the capped values keeps the earlier token when rounding creates a tie.
func GreedyCapped(logits []float32, multiplier, cap float32) int {
	transform := SoftcapFunc(multiplier, cap)
	best := -1
	var peak, score float32
	for i, v := range logits {
		if v != v {
			return -1
		}
		if best >= 0 && v <= peak {
			continue
		}
		peak = v
		capped := transform(v)
		if best < 0 || capped > score {
			best, score = i, capped
		}
	}
	return best
}

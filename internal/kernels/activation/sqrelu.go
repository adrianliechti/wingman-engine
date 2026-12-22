package activation

import "math"

// SquaredReLU applies Mistral's soft cap before squaring the positive part.
func SquaredReLU(x float32) float32 {
	v := max(float32(0), 16*float32(math.Tanh(float64(x/16))))
	return v * v
}

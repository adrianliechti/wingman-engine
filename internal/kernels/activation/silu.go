package activation

import "math"

func Sigmoid(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }
func SiLU(x float32) float32    { return x * Sigmoid(x) }

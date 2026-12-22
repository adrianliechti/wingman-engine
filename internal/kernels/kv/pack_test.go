package kv

import (
	"math"
	"testing"
)

func TestPackedKV(t *testing.T) {
	for _, bits := range []int{4, 8} {
		src := make([]float32, 96)
		for i := range 32 {
			src[32+i] = float32(i - 16)
			src[64+i] = float32(16-i) / 16
		}
		packed := make([]float32, 3*(bits+1))
		Pack(packed, src, bits)
		for i, x := range src {
			peak := []float64{0, 16, 1}[i/32]
			limit := peak/float64(int(1)<<(bits-1)-1)/2 + 1e-6
			if v := Value(packed, i, bits); !(math.Abs(float64(v-x)) <= limit) {
				t.Fatalf("%d-bit KV, element %d: %g, want %g within %g", bits, i, v, x, limit)
			}
		}
	}
}

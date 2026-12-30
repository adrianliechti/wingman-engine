//go:build cgo

package dense

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"
)

func TestBF16Rows(t *testing.T) {
	const n, k = 1031, 256
	rng := rand.New(rand.NewPCG(11, 17))
	x := make([]float32, 32*k)
	for i := range x {
		x[i] = rng.Float32() - .5
	}
	w := make([]float32, n*k)
	data := make([]byte, 2*n*k)
	for i := range w {
		bits := math.Float32bits(rng.Float32()-.5) & 0xffff0000
		w[i] = math.Float32frombits(bits)
		binary.LittleEndian.PutUint16(data[i*2:], uint16(bits>>16))
	}
	for _, rows := range []int{1, 2, 3, 4, 5, 6, 8, 13, 32} {
		got := make([]float32, n*rows)
		if !BF16Rows(got, x, data, rows, n, k) {
			t.Fatal("rejected shape")
		}
		for i, v := range got {
			want := Dot(x[i/n*k:][:k], w[(i%n)*k:])
			if !(math.Abs(float64(v-want)) < 1e-5) {
				t.Fatalf("%d rows, index %d, got %g want %g", rows, i, v, want)
			}
		}
	}
}

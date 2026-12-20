package engine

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
		packKV(packed, src, bits)
		for i, x := range src {
			peak := []float64{0, 16, 1}[i/32]
			limit := peak/float64(int(1)<<(bits-1)-1)/2 + 1e-6
			if v := kvValue(packed, i, bits); !(math.Abs(float64(v-x)) <= limit) {
				t.Fatalf("%d-bit KV, element %d: %g, want %g within %g", bits, i, v, x, limit)
			}
		}
	}
	if _, err := Open(qFixture(t), Options{KVBits: 3}); err == nil {
		t.Fatal("invalid KV precision accepted")
	}
}

func TestKVEstimates(t *testing.T) {
	dir := qFixture(t)
	r, err := Inspect(dir)
	if err != nil {
		t.Fatal(err)
	}
	for bits, expected := range map[int]int64{32: r.KVBytesAt4096, 8: r.KVBytesAt4096Int8, 4: r.KVBytesAt4096Int4} {
		model, err := Open(dir, Options{KVBits: bits, Context: r.ContextLimit})
		if err != nil {
			t.Fatal(err)
		}
		p := model.run.(*cpuRunner)
		var actual int64
		for _, op := range p.p.Steps {
			if op.Kind == "score" || op.Kind == "mix" || op.Kind == "index_score" {
				actual += int64(len(p.values[op.Y])) * 4
			}
		}
		model.Close()
		if expected != actual {
			t.Fatalf("KV bits=%d estimate %d, actual %d", bits, expected, actual)
		}
	}
}

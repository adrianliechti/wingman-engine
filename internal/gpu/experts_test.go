package gpu

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestExpertSlots(t *testing.T) {
	const n = 16
	type key struct{ layer, id int }
	s := newExpertSlots(n)
	var device [n]key
	random := rand.New(rand.NewPCG(0, 1))
	for step := 1; step <= 200; step++ {
		layer := 1 + random.IntN(7)
		var choices []float32
		want := map[key]bool{}
		for range 1 + random.IntN(25) {
			id := random.IntN(n)
			choices = append(choices, float32(id), random.Float32())
			want[key{layer, id}] = true
		}
		if step%10 == 0 { // exercise dense dispatch and hits at the end of a batch
			for id := range n {
				choices = append(choices, float32(id), 0.25)
				want[key{layer, id}] = true
			}
		}
		original := slices.Clone(choices)
		expect := 0
		for k := range want {
			if slices.Contains(device[:], k) {
				expect++
			}
		}
		hits, misses, changed, err := s.route(layer, choices)
		if err != nil || hits != expect || hits+misses != len(want) || changed == slices.Equal(original, choices) {
			t.Fatalf("step %d: got %d hits %d misses changed %t, wanted %d of %d: %v", step, hits, misses, changed, expect, len(want), err)
		}
		uploads := 0
		for _, span := range s.pending {
			for i := range span.count {
				device[span.dst+i] = key{layer, span.src + i}
				uploads++
			}
		}
		if uploads != misses {
			t.Fatalf("step %d: uploaded %d experts for %d misses", step, uploads, misses)
		}
		for i := 0; i < len(choices); i += 2 {
			k := key{layer, int(original[i])}
			if device[int(choices[i])] != k || original[i+1] != choices[i+1] {
				t.Fatalf("step %d: incorrect mapping for %+v", step, k)
			}
		}
	}
}

func TestExpertSlotEviction(t *testing.T) {
	s := newExpertSlots(2)
	for i, layer := range []int{0, 1, 0, 2, 0, 1} {
		hits, _, _, err := s.route(layer, []float32{0, 1})
		if err != nil || (hits == 1) != (i == 2 || i == 4) {
			t.Fatalf("step %d: got %d hits, %v", i, hits, err)
		}
	}
	for _, bad := range []float32{-1, 2, 0.5, float32(math.NaN()), float32(math.Inf(1))} {
		if _, _, _, err := s.route(0, []float32{bad, 1}); err == nil {
			t.Errorf("accepted invalid expert ID %v", bad)
		}
	}
}

func BenchmarkExpertSlots(b *testing.B) {
	slots := newExpertSlots(256)
	var choices [16]float32
	b.ReportAllocs()
	for i := range b.N {
		for k := range 8 {
			choices[2*k] = float32((k*31 + i%5*17 + i/40) % 256)
		}
		if _, _, _, err := slots.route(i%5, choices[:]); err != nil {
			b.Fatal(err)
		}
	}
}

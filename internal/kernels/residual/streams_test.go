package residual

import (
	"slices"
	"testing"
)

func TestStreams(t *testing.T) {
	streams := []float32{2, 4, 6, 8}
	dst := make([]float32, 2)
	MixStreams(dst, streams, []float32{0, 100, 100, 0}, 2)
	if want := []float32{3.5, 4}; !slices.Equal(dst, want) {
		t.Fatalf("mixed = %v, want %v", dst, want)
	}
	Inject(streams, dst, []float32{0, 100}, 2)
	if want := []float32{5.5, 8, 13, 16}; !slices.Equal(streams, want) {
		t.Fatalf("injected = %v, want %v", streams, want)
	}
	Add(streams, streams, dst, 2, .5)
	if want := []float32{4.5, 6, 8.25, 10}; !slices.Equal(streams, want) {
		t.Fatalf("broadcast add = %v, want %v", streams, want)
	}
}

func TestMistralStreams(t *testing.T) {
	streams := []float32{2, 4, 10, 20}
	dst := []float32{1, 1}
	MistralRead(dst, streams, []float32{0, 100})
	if want := []float32{11, 22}; !slices.Equal(dst, want) {
		t.Fatalf("read = %v, want %v", dst, want)
	}
	MistralWrite(streams, dst, []float32{0, 100}, []float32{100, -100})
	if want := []float32{13, 26, 31, 62}; !slices.Equal(streams, want) {
		t.Fatalf("write = %v, want %v", streams, want)
	}
}

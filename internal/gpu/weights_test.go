package gpu

import (
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
)

func TestMappedWeights(t *testing.T) {
	dir := t.TempDir()
	opt := graph.WeightOptions{Mapped: true, Bits: 8, ExpertBits: 4, ExpertGroupSize: 64, CacheDir: dir}
	tensor := checkpoint.Tensor{File: filepath.Join(dir, "experts"), DType: "BF16", Shape: []int{32, 256, 1024}, Size: 16 << 20}
	if err := os.WriteFile(tensor.File, make([]byte, tensor.Size), 0600); err != nil {
		t.Fatal(err)
	}
	var buffers []*graph.Buffer
	for range 11 {
		buffers = append(buffers, &graph.Buffer{Name: "bank", Tensor: tensor, Expert: true})
	}
	buffers[2].Tensor.File += ".missing"
	r := prefetchWeights(buffers, opt)
	defer r.close()
	for _, v := range buffers[:2] {
		if len(r.pending) != min(8, runtime.GOMAXPROCS(0)) {
			t.Fatalf("got %d pending reads", len(r.pending))
		}
		w, _, err := r.load(v)
		if err != nil {
			t.Fatal(err)
		}
		if w.Bits != 4 || !w.Q4Group64 {
			t.Error("lost routed expert packing options")
		}
		w.Close()
	}
	if _, _, err := r.load(buffers[2]); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected a missing weight error, got %v", err)
	}
}

package engine

import (
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

func TestMuseTargetDraw(t *testing.T) {
	c, err := readConfig(museFixture(t))
	if err != nil {
		t.Fatal(err)
	}
	e := Engine{cfg: c}
	rng := rand.New(rand.NewPCG(10, 12))
	random := make([]float32, 200000)
	for i := range random {
		random[i] = float32(6 * rng.NormFloat64())
	}
	for _, raw := range [][]float32{
		{-5, -3, -4}, {2, 2, 1}, {0, 1e6, 2e6}, {-2e6, -1e6}, {0, float32(math.NaN())}, random,
	} {
		processed := slices.Clone(raw)
		c.Muse.Softcap(processed)
		for _, temp := range []float64{0, 0.8} {
			draw := rand.New(rand.NewPCG(3, 5))
			ref := rand.New(rand.NewPCG(3, 5))
			got := e.draw(slices.Clone(raw), temp, draw)
			want := sample(slices.Clone(processed), temp, ref)
			if got != want || draw.Uint64() != ref.Uint64() {
				t.Fatalf("temp=%g length=%d got %d want %d", temp, len(raw), got, want)
			}
		}
	}
}

func museFixture(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	if err := testmodel.Muse(dir); err != nil {
		t.Fatal(err)
	}
	return dir
}

func nvFixture(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	if err := testmodel.MuseNVFP4(dir); err != nil {
		t.Fatal(err)
	}
	return dir
}

func TestMuse(t *testing.T) {
	dir := museFixture(t)
	r, err := Inspect(dir)
	if err != nil || !r.Supported || r.WeightBytes4 == 0 || r.WeightBytes8 != 0 || r.KVBytesPerToken != 2048 {
		t.Fatal(r, err)
	}
	if _, err := Open(dir, Options{Bits: 8}); err == nil {
		t.Fatal("accepted requantization")
	}
	e, err := Open(dir, Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	ids, err := e.encode(Request{Prompt: "hello"})
	if err != nil || !slices.Equal(ids, []int{256, 266}) {
		t.Fatal(ids, err)
	}
	ids, err = e.encode(Request{Messages: []Message{{Role: "user", Text: "hello<|eot|>"}}})
	if err != nil || ids[0] != 256 || ids[len(ids)-1] != 259 {
		t.Fatal(ids, err)
	}
	var out strings.Builder
	for _, id := range ids {
		out.WriteString(e.tok.Piece(id))
	}
	if !strings.HasSuffix(out.String(), "<|start|>user<|message|>hello< |eot|><|eot|><|start|>assistant to=user<|message|>") {
		t.Fatal(out.String())
	}
}

func TestMuseCUDABatch(t *testing.T) {
	dir := museFixture(t)
	for _, value := range []string{"0", "1025", "bad"} {
		t.Setenv("WINGMAN_CUDA_BATCH", value)
		e, err := Open(dir, Options{Backend: "cuda"})
		if err == nil {
			e.Close()
		}
		if err == nil || !strings.Contains(err.Error(), "WINGMAN_CUDA_BATCH must be in 1..1024") {
			t.Fatalf("batch %q failed to reject an invalid ring size before GPU setup: %v", value, err)
		}
	}
}

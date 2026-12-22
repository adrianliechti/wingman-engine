package engine

import (
	"context"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/chatterbox"
	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/gpu"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/kernels/activation"
	"github.com/adrianliechti/wingman-engine/internal/kernels/attention"
	"github.com/adrianliechti/wingman-engine/internal/kernels/convolution"
)

func TestGPUAudioKernels(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("set WINGMAN_TEST_GPU for speech kernel parity")
	}
	checkAudioKernels(t, backend)
}

func checkAudioKernels(t *testing.T, backend string) {
	dev, err := gpu.NewEncoderDevice(backend)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	g := dev.(chatterbox.Accelerator)
	rng := rand.New(rand.NewPCG(13, 17))
	values := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = rng.Float32() - 0.5
		}
		return x
	}
	check := func(got, want []float32) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("size %d, want %d", len(got), len(want))
		}
		for i, v := range want {
			if !(math.Abs(float64(got[i]-v)) < 3e-4*(1+math.Abs(float64(v)))) {
				t.Fatalf("element %d: got %g, want %g", i, got[i], v)
			}
		}
	}
	t.Run("temporal", func(t *testing.T) {
		for _, tc := range []struct {
			n, in, out, size, dilation int
			snake                      bool
		}{
			{1, 3, 5, 3, 1, false}, {37, 64, 64, 11, 5, true}, {8211, 5, 7, 7, 3, true},
		} {
			x := values(tc.n * tc.in)
			w := values(tc.out * tc.in * tc.size)
			var alpha []float32
			src := slices.Clone(x)
			if tc.snake {
				alpha = values(tc.in)
				activation.Snake(src, x, alpha)
			}
			want, got := make([]float32, tc.n*tc.out), make([]float32, tc.n*tc.out)
			convolution.Dilated1D(want, make([]float32, len(src)*tc.size), src, w, tc.in, tc.out, tc.size, tc.dilation, 0)
			if err := g.Temporal(got, x, w, alpha, tc.in, tc.out, tc.size, tc.dilation); err != nil {
				t.Fatal(err)
			}
			check(got, want)
		}
	})
	t.Run("relative", func(t *testing.T) {
		const heads = 3
		const width = heads * 64
		for _, n := range []int{1, 67, 131} {
			q, k, v := values(n*width), values(n*width), values(n*width)
			pos, u, b := values((2*n-1)*width), values(width), values(width)
			want := slices.Clone(q)
			attention.Relative(context.Background(), want, k, v, pos, u, b, heads, 64)
			if err := g.RelativeAttention(q, k, v, pos, u, b, heads); err != nil {
				t.Fatal(err)
			}
			check(q, want)
		}
	})
	t.Run("speech decoder", func(t *testing.T) {
		const dim, limit = 64, 128
		p := &graph.Program{Config: graph.Config{Type: chatterbox.Architecture, MaxLen: limit, Hidden: dim, Dim: dim, Heads: 1, KVHeads: 1, Vocab: dim, Layers: 1}}
		p.Lexical = p.Alloc(3 * dim)
		p.Table = speechTable(values(3 * dim * limit))
		bias := p.Alloc(3 * dim)
		bias.Name, bias.Vector = "bias", true
		file := filepath.Join(t.TempDir(), "bias")
		raw, err := binary.Append(nil, binary.LittleEndian, values(3*dim))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(file, raw, 0600); err != nil {
			t.Fatal(err)
		}
		bias.Tensor = checkpoint.Tensor{File: file, Size: int64(len(raw)), Shape: []int{3 * dim}, DType: "F32"}
		q, k, v, s := p.Alloc(dim), p.Alloc(limit*dim), p.Alloc(limit*dim), p.Alloc(limit)
		p.Op("slice_bias", q, p.Lexical, bias, nil, 1, dim, 0, 0)
		p.Op("slice_bias", k, p.Lexical, bias, nil, 1, dim, dim, dim)
		p.Op("slice_bias", v, p.Lexical, bias, nil, 1, dim, dim, 2*dim)
		p.Op("score", s, q, k, nil, 1, dim, dim, 1)
		p.Op("softmax", s, s, nil, nil, 1, 0, 0, 0)
		p.Op("mix", q, s, v, nil, dim, dim, dim, 1)
		p.Output = len(p.Steps)
		p.Op("gelu", p.Alloc(dim), q, bias, nil, 1, dim, 0, 0).GELU = true
		ref, err := newCPU(p, Options{Context: limit})
		if err != nil {
			t.Fatal(err)
		}
		defer ref.Close()
		candidate, err := newGPU(p, Options{Backend: backend, Context: limit})
		if err != nil {
			t.Fatal(err)
		}
		defer candidate.Close()
		for _, span := range [][2]int{{0, 31}, {31, 1}, {32, 42}, {1, 5}} {
			ids := make([]int, span[1])
			want, err := ref.Forward(context.Background(), ids, span[0])
			if err != nil {
				t.Fatal(err)
			}
			got, err := candidate.Forward(context.Background(), ids, span[0])
			if err != nil {
				t.Fatal(err)
			}
			check(got, want)
		}
	})
}

type speechTable []float32

func (s speechTable) Open() error                    { return nil }
func (s speechTable) Close()                         {}
func (s speechTable) Bytes() int64                   { return int64(4 * len(s)) }
func (s speechTable) NewSession() graph.TableSession { return s }
func (s speechTable) Resume([]int)                   {}
func (s speechTable) Rewind(int)                     {}
func (s speechTable) Checkpoint(bool)                {}
func (s speechTable) Fetch(dst []float32, ids []int, pos int) error {
	copy(dst, s[pos*3*64:][:len(ids)*3*64])
	return nil
}

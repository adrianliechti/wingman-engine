//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

import (
	"context"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
	"github.com/adrianliechti/wingman-engine/pkg/model/gemma"
)

func TestGPUExpertCache(t *testing.T) {
	if Backend != "scalar-test" && os.Getenv("WINGMAN_TEST_GPU") != Backend {
		t.Skip("run task test-gpu")
	}
	const limit = 192
	t.Setenv("WINGMAN_METAL_BATCH", "64")
	t.Setenv("WINGMAN_CUDA_BATCH", "64")
	cfg, q, snap := qwenFixture(t, testmodel.MTP)
	data, gsnap := fixture(t, func(path string) error { return testmodel.Gemma(path, true, false) })
	gcfg, g, err := gemma.Parse(data)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name               string
		bits, group, banks int
		gemma              bool
	}{
		{"source", 0, 0, 1, false},
		{"int4", 4, 0, 1, false},
		{"int4-group64", 4, 64, 2, false},
		{"int8", 8, 0, 1, false},
		{"gemma", 4, 0, 1, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			plan := func() *graph.Program {
				t.Helper()
				var p *graph.Program
				var err error
				if tc.gemma {
					p, err = g.Plan(gcfg, gsnap, limit)
				} else {
					p, err = q.PlanMTP(cfg, snap, limit)
				}
				if err != nil {
					t.Fatal(err)
				}
				if err := p.PackKV(8); err != nil {
					t.Fatal(err)
				}
				return p
			}
			opt := Options{
				Backend: Backend, Context: limit, KVBits: 8, MTP: !tc.gemma, GPUSampling: Backend != "scalar-test",
				WeightOptions: graph.WeightOptions{Bits: tc.bits, ExpertGroupSize: tc.group, Mapped: true, CacheDir: t.TempDir()},
			}
			run := func(cap int64) ([]float32, ExpertCacheStats) {
				t.Helper()
				opt.ExpertCacheBytes = cap
				opt.CUDAGraphs = cap > 0 && Backend == "cuda"
				ex, err := New(plan(), opt)
				if err != nil {
					t.Fatal(err)
				}
				defer ex.Close()
				b := ex.(*Executor)
				ctx := context.Background()
				var scores []float32
				ids := make([]int, 100)
				for i := range ids {
					ids[i] = i + 1
				}
				for _, span := range [][2]int{{0, 81}, {81, 82}, {82, 83}, {83, 86}} {
					out, err := b.Forward(ctx, ids[span[0]:span[1]], span[0])
					if err != nil {
						t.Fatal(err)
					}
					scores = append(scores, out...)
				}
				if !tc.gemma {
					draft, err := b.Propose(ctx, ids[:86], ids[86], 2)
					if err != nil {
						t.Fatal(err)
					}
					out, err := b.Verify(ctx, append([]int{ids[86]}, draft...), 86)
					if err != nil {
						t.Fatal(err)
					}
					scores = append(scores, out...)
					if err := b.Commit(1, 3); err != nil {
						t.Fatal(err)
					}
				}
				if opt.GPUSampling {
					pos := 87
					if tc.gemma {
						pos = 86
					}
					token, err := b.ForwardToken(ctx, ids[pos], pos, graph.Sampling{TopK: 1, Reset: true})
					if err != nil {
						t.Fatal(err)
					}
					scores = append(scores, float32(token))
				}
				if cap > 0 && (b.experts == nil || b.cudaGraphs) {
					t.Fatal("expected offloading with direct dispatch")
				}
				return scores, b.ExpertCache().Snapshot()
			}
			want, base := run(0)
			if base.WeightBytes == 0 || base.WeightBytes != base.DeviceBytes || base.UploadBytes != 0 {
				t.Fatalf("resident stats %+v", base)
			}
			layers := 3
			if tc.gemma {
				layers = 2
			}
			layerBytes := base.WeightBytes / int64(layers)
			budget := layerBytes * int64(tc.banks)
			got, stats := run(budget)
			if stats.DeviceBytes != budget || stats.WeightBytes != base.WeightBytes || stats.Misses == 0 ||
				stats.UploadBytes != stats.Misses*layerBytes/4 {
				t.Fatalf("offload stats %+v for budget %d", stats, budget)
			}
			if !slices.Equal(want, got) {
				for i, v := range want {
					if v != got[i] {
						t.Fatalf("logit %d resident %g, offloaded %g", i, v, got[i])
					}
				}
			}
			t.Logf("matched %d values: %+v", len(got), stats)
			if tc.name == "int4" {
				opt.ExpertCacheBytes = layerBytes - 1
				if _, err := New(plan(), opt); err == nil || !strings.Contains(err.Error(), "to fit one routed layer") {
					t.Fatalf("undersized budget: %v", err)
				}
			}
		})
	}
}

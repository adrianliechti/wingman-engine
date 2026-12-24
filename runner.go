package engine

import (
	"fmt"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/cpu"
	"github.com/adrianliechti/wingman-engine/internal/gpu"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/jina"
)

func newEncoderDevice(backend string, cache *checkpoint.FloatCache) (jina.Device, error) {
	switch backend {
	case "", "cpu":
		return cpu.NewEncoderDevice(cache), nil
	case "metal", "cuda":
		return gpu.NewEncoderDevice(backend)
	default:
		return nil, fmt.Errorf("unknown backend %q", backend)
	}
}

func (o Options) weightOptions() graph.WeightOptions {
	return graph.WeightOptions{
		Bits: o.Bits, ExpertBits: o.ExpertBits, ExpertGroupSize: o.ExpertGroupSize,
		CacheDir: o.CacheDir, Mapped: o.Backend != "" && o.Backend != "cpu",
	}
}

func newGPU(p *graph.Program, o Options) (graph.Executor, error) {
	return gpu.New(p, gpu.Options{
		WeightOptions: o.weightOptions(), Backend: o.Backend, Context: o.Context, KVBits: o.KVBits,
		Parallel: o.Parallel, PagedKV: o.PagedKV,
		MTP: o.MTP, DraftTree: o.DraftTree, DraftTokens: o.DraftTokens,
		GPUSampling: o.GPUSampling, CUDAGraphs: o.CUDAGraphs, ExpertCacheBytes: o.ExpertCacheBytes,
	})
}

// cpuRunner owns the checkpoint resources for one engine. The CPU
// executor borrows them until the runner closes.
type cpuRunner struct {
	p       *graph.Program
	values  map[*graph.Buffer][]float32
	weights map[*graph.Buffer]*checkpoint.Weight
	nvFiles checkpoint.NVFP4Files
	*cpu.Executor
}

func newCPU(p *graph.Program, o Options) (graph.Executor, error) {
	if p.Lexical != nil {
		if err := p.Table.Open(); err != nil {
			return nil, err
		}
	}
	b := &cpuRunner{p: p, values: make(map[*graph.Buffer][]float32), weights: make(map[*graph.Buffer]*checkpoint.Weight)}
	weights := o.weightOptions()
	for _, v := range p.Buffers {
		if v.Name == "" {
			if !o.PagedKV || v.KVRows == 0 {
				b.values[v] = make([]float32, v.N)
			}
			continue
		}
		if bank, ok := v.Packed.(*checkpoint.RoutedNVFP4); ok {
			if b.nvFiles == nil {
				b.nvFiles = make(checkpoint.NVFP4Files)
			}
			w, err := bank.Map(b.nvFiles)
			if err != nil {
				b.Close()
				return nil, fmt.Errorf("%s: %w", v.Name, err)
			}
			b.weights[v] = w
			continue
		}
		w, data, err := weights.Load(v)
		if err != nil {
			b.Close()
			return nil, err
		}
		if w != nil {
			b.weights[v] = w
		} else {
			b.values[v] = data
		}
	}
	b.Executor = cpu.New(p, b.values, b.weights, o.Context)
	if o.PagedKV {
		if err := b.EnablePaging(); err != nil {
			b.Close()
			return nil, err
		}
	}
	return b, nil
}

func (b *cpuRunner) Close() {
	if b.Executor != nil {
		b.Session().Close()
	}
	if b.p.Table != nil {
		b.p.Table.Close()
	}
	for _, w := range b.weights {
		w.Close()
	}
	b.nvFiles.Close()
	b.Executor = nil
	b.values = nil
	b.weights = nil
}

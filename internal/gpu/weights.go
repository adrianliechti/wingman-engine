package gpu

import (
	"runtime"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
)

// Validate large cached matrices while earlier ones are being uploaded.
// Only the binding thread converts uncached weights or calls the GPU.
type mappedWeights struct {
	opt         graph.WeightOptions
	hostExperts bool
	remaining   []*graph.Buffer
	pending     map[*graph.Buffer]<-chan *checkpoint.Weight
}

func prefetchWeights(buffers []*graph.Buffer, opt graph.WeightOptions) *mappedWeights {
	r := &mappedWeights{opt: opt, remaining: buffers, pending: make(map[*graph.Buffer]<-chan *checkpoint.Weight)}
	r.advance()
	return r
}

func (r *mappedWeights) advance() {
	dir := r.opt.CacheDir
	limit := min(8, runtime.GOMAXPROCS(0))
	for len(r.pending) < limit && len(r.remaining) > 0 {
		v := r.remaining[0]
		r.remaining = r.remaining[1:]
		bits := v.Bits(r.opt.Bits, r.opt.ExpertBits)
		if v.Packed != nil || v.Tensor.Size < 16<<20 || v.Tensor.StoredBits() == 0 && (dir == "" || !v.Tensor.Packed(bits)) {
			continue
		}
		t := r.opt.Tensor(v)
		ready := make(chan *checkpoint.Weight, 1)
		r.pending[v] = ready
		go func() { ready <- t.MapCached(bits, dir) }()
	}
}

func (r *mappedWeights) load(v *graph.Buffer) (*checkpoint.Weight, []float32, error) {
	if ready := r.pending[v]; ready != nil {
		w := <-ready
		delete(r.pending, v)
		r.advance()
		if w != nil {
			return w, nil, nil
		}
	}
	opt := r.opt
	if r.hostExperts && v.Expert {
		// Offloaded source weights may use unaligned file mappings.
		opt.Mapped = false
	}
	return opt.Load(v)
}

// Failed opens must also join the readers and release unused mappings.
func (r *mappedWeights) close() {
	for _, ready := range r.pending {
		if w := <-ready; w != nil {
			w.Close()
		}
	}
	clear(r.pending)
}

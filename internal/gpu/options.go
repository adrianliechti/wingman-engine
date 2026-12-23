// Package gpu binds decoder graphs and encoder operations to a native device.
package gpu

import (
	"fmt"
	"os"
	"strconv"

	"github.com/adrianliechti/wingman-engine/internal/graph"
)

// Options describes the device, precision and speculative decoding settings.
type Options struct {
	graph.WeightOptions
	Backend          string
	Context, KVBits  int
	Parallel         int
	MTP, DraftTree   bool
	PagedKV          bool
	GPUSampling      bool
	CUDAGraphs       bool
	DraftTokens      int
	ExpertCacheBytes int64
}

// ConfiguredBatch checks an optional prompt batch override against the device limit.
func ConfiguredBatch(key string, fallback, limit int) (int, error) {
	s := os.Getenv(key)
	if s == "" {
		return fallback, nil
	}
	n, err := strconv.Atoi(s)
	if err != nil || n < 1 || n > limit {
		return 0, fmt.Errorf("%s must be in 1..%d", key, limit)
	}
	return n, nil
}

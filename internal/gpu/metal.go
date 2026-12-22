//go:build darwin && cgo && !kerneltest

package gpu

// #include "gpu.h"
import "C"

import (
	_ "embed"
	"fmt"
)

// Recompile the Metal host when its pipeline registry changes.
//
//go:embed metal.def
var _ string

const Backend = "metal"

// Only used by the comparison benchmark between complete prompt replays.
func (b *Executor) BenchmarkMode(chunk, level int) {
	b.chunk = min(chunk, len(b.tokens))
	var flags C.uint
	if level >= 1 {
		flags |= C.WM_MULTIROW | C.WM_ATTN
	}
	if level >= 2 {
		flags |= C.WM_RESIDUAL
	}
	if level >= 3 {
		flags |= C.WM_WIDE
	}
	C.wm_metal_tune(b.device, flags)
	b.updatePitch()
}

// Return per-token averages for the previous benchmark phase.
func (b *Executor) BenchmarkStats(tokens int) string {
	s := C.wm_metal_reset_stats(b.device)
	ngram := b.ngramTime
	b.profile, b.ngramTime = true, 0
	if tokens == 0 {
		return ""
	}
	ms := 1000 / float64(tokens)
	gpu := "unavailable"
	if s.timed == s.buffers && s.timed > 0 {
		gpu = fmt.Sprintf("%.2f ms", float64(s.gpu_seconds)*ms)
	}
	return fmt.Sprintf("  Metal per token  n-gram wait %.2f ms  encode %.2f ms  GPU %s  (%d buffers, %d dispatches, %d tiled)\n",
		ngram.Seconds()*ms, float64(s.encode_seconds)*ms, gpu, s.buffers, s.dispatches, s.tiled)
}

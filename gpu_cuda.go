//go:build linux && cgo && cuda && !kerneltest

package engine

import "fmt"

const nativeBackend = "cuda"

func (b *nativeGPU) benchmarkStats(tokens int) string {
	elapsed := b.ngramTime
	b.profile, b.ngramTime = true, 0
	if tokens == 0 || b.table == nil {
		return ""
	}
	return fmt.Sprintf("  CUDA n-gram wait %.3f ms/token\n", elapsed.Seconds()*1000/float64(tokens))
}

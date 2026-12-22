//go:build darwin && arm64 && cgo

package dense

import (
	"runtime"
	"slices"
	"sync"
	"testing"
)

// A single product can pass even when preemption corrupts Accelerate's
// intermediate values. Exercise the same projection across GC cycles.
func TestMultiplyDuringGC(t *testing.T) {
	const m, n, k = 128, 256, 128
	x, w := make([]float32, m*k), make([]float32, n*k)
	for i := range x {
		x[i] = float32(i%13 - 4)
	}
	for i := range w {
		w[i] = float32(i%11 - 3)
	}
	want := make([]float32, m*n)
	Multiply(want, x, w, m, n, k)
	var wg sync.WaitGroup
	start := make(chan struct{})
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			dst := make([]float32, m*n)
			<-start
			for i := range 500 {
				Multiply(dst, x, w, m, n, k)
				if !slices.Equal(dst, want) {
					t.Errorf("inconsistent matrix product at iteration %d", i)
					return
				}
			}
		}()
	}
	close(start)
	for range 12 {
		runtime.GC()
	}
	wg.Wait()
}

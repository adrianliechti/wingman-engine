// Package dense implements CPU matrix operations shared by the vision and diffusion models.
package dense

import (
	"runtime"
	"sync"
)

func Parallel(n, work int, fn func(int)) {
	workers := min(n, runtime.GOMAXPROCS(0), 12)
	if workers <= 1 || n*work < 1<<17 {
		for i := range n {
			fn(i)
		}
		return
	}
	var wg sync.WaitGroup
	for i := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := i * n / workers; j < (i+1)*n/workers; j++ {
				fn(j)
			}
		}()
	}
	wg.Wait()
}

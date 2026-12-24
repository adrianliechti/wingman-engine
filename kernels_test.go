//go:build cgo && kerneltest

package engine

import (
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/gpu"
)

func TestKernels(t *testing.T) {
	t.Run("audio", func(t *testing.T) { checkAudioKernels(t, gpu.Backend) })
	t.Run("gemma", func(t *testing.T) { checkGemmaDevice(t, gpu.Backend) })
	t.Run("jina", func(t *testing.T) { checkJinaDevice(t, gpu.Backend) })
	t.Run("vision", func(t *testing.T) { checkVisionDevice(t, gpu.Backend) })
	t.Run("image", func(t *testing.T) { checkImageKernels(t, gpu.Backend) })
	t.Run("encoder", func(t *testing.T) { checkEncoderLayers(t, gpu.Backend, [][2]int{{5, 3}, {2, 4}}) })
	checkPredictors(t, gpu.Backend)
	checkMistralDevice(t, gpu.Backend)
	t.Run("inkling", func(t *testing.T) { checkFixture(t, inklingFixture(t), gpu.Backend, 1e-4, []int{4}) })
	checkFixture(t, nvFixture(t), gpu.Backend, 1e-4, []int{4})
	for _, batch := range []string{"1", "7", "32", "64"} {
		t.Run("batch"+batch, func(t *testing.T) {
			t.Setenv("WINGMAN_METAL_BATCH", batch)
			checkQ4Device(t, gpu.Backend, 1e-4)
			checkFixture(t, museFixture(t), gpu.Backend, 1e-4, []int{4})
		})
	}
}

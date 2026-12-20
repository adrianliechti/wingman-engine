package qwenimage

import (
	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/vision"
)

// Device extends the vision operations with VAE convolutions.
// Only diffusion weights are reused across steps.
type Device interface {
	vision.Device
	CacheWeights(bool)
	// Denoise updates x in place. Return false to use the bounded projection
	// path when a grid is too large for a single device batch.
	Denoise(x, modulation, rotations []float32, layers []Layer, eps float32) (bool, error)
	Convolve(dst, x, bias, gain []float32, weight checkpoint.Visual, width, height, in, out, size, step int) error
}

// Layer is one diffusion block with the clean prompt's rotated keys and values.
type Layer struct {
	Q, K, V, O, Gate, Up, Down checkpoint.Visual
	QNorm, KNorm               checkpoint.Visual
	PrefixK, PrefixV           []float32
}

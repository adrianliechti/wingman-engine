package vision

import "github.com/adrianliechti/wingman-engine/internal/checkpoint"

// Device provides the image operations shared by vision and diffusion.
// Attention replaces q with the result. K/V are row-major and the optional
// prefix is already rotated. Heads up to 128 channels fit the SIMD kernel.
type Device interface {
	Project(dst, x []float32, weight checkpoint.Visual, in, out int) error
	Attention(q, k, v, prefixK, prefixV []float32, heads, kvHeads, dim int, causal bool) error
	Gated(dst, x []float32, gate, up, down checkpoint.Visual, hidden, intermediate int, gelu bool) error
	GELU(dst, x, bias []float32, up, down checkpoint.Visual, hidden, intermediate int, approximate bool) error
	Close()
}

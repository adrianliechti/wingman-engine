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

// LayerDevice can run every layer without returning the hidden rows to the
// CPU in between. It reports false for shapes it does not support.
type LayerDevice interface {
	EncodeLayers(x []float32, t Tower) (bool, error)
}

// Tower describes the layers and the rows of one batch of frames. The rows
// of each attention region are consecutive, given as start and end.
type Tower struct {
	Kind            string
	Layers          []Layer
	Heads           int
	Epsilon         float32
	Pairing         int        // see wm_attention_rotate
	Rotations       []Rotation // half a head per row
	Frames, Windows [][2]int
}

type Rotation struct{ Cos, Sin float32 }

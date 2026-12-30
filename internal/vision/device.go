package vision

import (
	"context"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
)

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
	Causal          bool
	Layers          []Layer
	Heads           int
	Epsilon         float32
	Pairing         int        // see wm_attention_rotate
	Rotations       []Rotation // half a head per row
	Frames, Windows [][2]int
}

type Rotation struct{ Cos, Sin float32 }

// Encode runs a transformer over already embedded rows. Text uses causal
// attention within each sequence. Temporal attention sees the entire clip.
func (t Tower) Encode(ctx context.Context, x []float32, device Device, cache *checkpoint.FloatCache) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if d, ok := device.(LayerDevice); ok {
		if done, err := d.EncodeLayers(x, t); done || err != nil {
			return err
		}
	}
	e := &Encoder{kind: t.Kind, hidden: t.Layers[0].O.Out, heads: t.Heads, epsilon: t.Epsilon, layers: t.Layers, cache: cache}
	w := workspace{Encoder: e, device: device, ctx: ctx, pairing: t.Pairing, causal: t.Causal}
	regions := make([][]int, len(t.Frames))
	for i, span := range t.Frames {
		region := make([]int, span[1]-span[0])
		for j := range region {
			region[j] = span[0] + j
		}
		regions[i] = region
	}
	w.encode(x, t.Rotations, regions, nil)
	if w.err != nil {
		return w.err
	}
	return ctx.Err()
}

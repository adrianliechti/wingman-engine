package chatterbox

import (
	"math"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/internal/kernels/activation"
)

// Accelerator extends the shared encoder device with S3Gen operations.
type Accelerator interface {
	Temporal(dst, x, w, alpha []float32, in, out, size, dilation int) error
	RelativeAttention(q, k, v, pos, u, b []float32, heads int) error
}

type binder struct{ audio.Binder }
type param = checkpoint.Visual
type linear = audio.Projection
type norm = audio.LayerNorm

func apply(x []float32, fn func(float32) float32) []float32 {
	dense.Parallel((len(x)+1023)/1024, 1024, func(i int) {
		for j := i * 1024; j < min(len(x), (i+1)*1024); j++ {
			x[j] = fn(x[j])
		}
	})
	return x
}

func silu(x []float32) []float32 { return apply(x, activation.SiLU) }

func mish(x []float32) []float32 {
	return apply(x, func(v float32) float32 {
		// tanh(softplus(x)) = 1 - 2 / (1 + (1 + exp(x))^2).
		s := 1 + math.Exp(float64(v))
		return v * float32(1-2/(1+s*s))
	})
}

func leaky(x []float32, slope float32) []float32 {
	for i, v := range x {
		if v < 0 {
			x[i] *= slope
		}
	}
	return x
}

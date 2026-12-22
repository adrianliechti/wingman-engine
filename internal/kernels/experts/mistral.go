package experts

import "github.com/adrianliechti/wingman-engine/internal/kernels/activation"

// MistralRoute includes the balancing bias only when selecting experts.
// The mix uses the original sigmoid scores and the model's routed scale.
func MistralRoute(dst, logits, bias []float32, scale float32) {
	selectTop(dst, len(logits), func(i int) float32 { return activation.Sigmoid(logits[i]) + bias[i] })
	var sum float32
	for i := 1; i < len(dst); i += 2 {
		v := activation.Sigmoid(logits[int(dst[i-1])])
		dst[i] = v
		sum += v
	}
	if scale == 0 {
		scale = 3.16
	}
	for i := 1; i < len(dst); i += 2 {
		dst[i] = dst[i] / sum * scale
	}
}

//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

// #include "gpu.h"
import "C"

import (
	"errors"
	"math"
	"unsafe"
)

// BindMedia installs temporary prompt embeddings and rotary positions.
func (b *Executor) BindMedia(rows map[int][]float32, axes [][3]uint32) (func(), error) {
	var positions buffer
	// RoPE has no weight. Bind the three-axis positions in that slot for
	// the duration of this request, including target verification.
	set := func(ptr buffer, enabled C.uint) {
		for _, ops := range [][]C.wm_op{b.commands, b.verifyOps, b.draftOps} {
			for i := range ops {
				if ops[i].kind == C.ATTENTION_ROPE {
					ops[i].weight = ptr
					ops[i].params.mrope = enabled
				}
			}
		}
	}
	if len(axes) > 0 {
		positions = C.wm_buffer(b.device, unsafe.Pointer(&axes[0]), C.size_t(12*len(axes)))
		if positions == nil {
			return nil, errors.New("cannot upload Qwen vision positions")
		}
		set(positions, 1)
	}
	b.mediaRows = rows
	return func() {
		b.mediaRows = nil
		if positions != nil {
			set(b.ple, 0)
			C.wm_release(positions)
		}
	}, nil
}

// Replace each attention triplet for a block of image embeddings.
// Absolute positions and K/V slots still come from the normal program.
// Global heads remain causal. Only sliding layers see future patches.
func gemmaMediaOps(ops []C.wm_op) []C.wm_op {
	media := make([]C.wm_op, 0, len(ops))
	for i := 0; i < len(ops); i++ {
		op := ops[i]
		if op.kind == C.ATTENTION_SCORE {
			mix := ops[i+2]
			op.kind, op.out, op.weight = C.ATTENTION_CAUSAL, mix.out, mix.y
			op.params.outStep = mix.params.outStep
			op.params.queryScale = C.float(1 / math.Sqrt(float64(op.params.width)))
			i += 2
		}
		media = append(media, op)
	}
	return media
}

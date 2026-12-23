//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

// #include "gpu.h"
import "C"

import (
	"github.com/adrianliechti/wingman-engine/internal/graph"
)

func (b *Executor) planAttention(steps []graph.Step, workspace int) map[*graph.Buffer]bool {
	// Attention and the learned indexer use separate scratch buffers.
	// Mistral scores a fixed number of selected keys per head, plus one
	// index score per position. Qwen and Muse can use full score rows.
	scores := make(map[*graph.Buffer]bool)
	blockMask := true
	for _, op := range steps {
		switch op.Kind {
		case "score":
			scores[op.Dst] = true
			if op.W == nil || op.Indirect || op.KVBits != 0 {
				blockMask = false
			}
			b.scoreHeads = max(b.scoreHeads, op.Groups)
			b.scoreWidth = max(b.scoreWidth, op.Dst.N)
		case "index_score", "m_index":
			b.chunk = min(b.chunk, max(1, workspace/op.Dst.N))
		}
	}
	if blockMask && b.scoreWidth > 0 {
		// Before the compact path takes over, a full chunk can end at
		// most one batch past the dense boundary. Short tails still
		// need a dense row per query. If compact kernels are disabled,
		// batchSize splits later requests to fit the same allocation.
		dense := b.scoreHeads * (2*C.WM_QWEN_BUDGET + b.chunk) * b.chunk
		tail := b.scoreWidth * min(16, b.chunk)
		workspace = min(workspace, max(dense, tail))
	}
	b.scoreSpace = max(workspace, b.scoreWidth)
	return scores
}

// A chunk needs enough score space for its last query. Earlier queries
// use the same pitch, even though fewer keys are visible to them.
func (b *Executor) batchSize(pos, remaining int, prompt bool) int {
	n := min(b.chunk, remaining)
	if prompt && b.session != nil && len(b.mediaRows) > 0 {
		visual := b.mediaRows[pos] != nil
		if b.visionAttention && visual {
			// A Gemma image is one attention block. The direct kernel
			// does not need space for materialized attention scores.
			n = min(len(b.tokens), remaining)
			for i := 1; i < n; i++ {
				if b.mediaRows[pos+i] == nil {
					return i
				}
			}
			return n
		}
		for i := 1; i < n; i++ {
			if (b.mediaRows[pos+i] != nil) != visual {
				n = i
				break
			}
		}
	}
	if n == 0 || b.scoreWidth == 0 {
		return n
	}
	// Some backends can split attention into slices or keep scores in
	// registers. The whole target graph must support the current chunk.
	if prompt && n >= C.WM_FUSED_MIN && pos+n <= b.fusedLimit {
		return n
	}
	// Long Qwen prompts can reuse the same allocation for a larger
	// batch when all attention layers use the compact score kernels.
	if prompt && b.compactPitch > 0 && pos >= 2*C.WM_QWEN_BUDGET && n >= 16 && n*b.compactPitch <= b.scoreSpace {
		return n
	}
	return min(n, b.scoreSpace/min(b.scoreWidth, b.scoreHeads*(pos+n)))
}

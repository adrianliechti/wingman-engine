package graph

import (
	"cmp"
	"slices"
)

// ScratchSlots assigns temporary activations to whole device buffers.
// Callers supply the batched sizes of activation rows in float32 elements.
// Keep persistent KV, parameters, recurrent histories and logits separate.
// The owner of a slot sets its size, even if bound after another user.
func (p *Program) ScratchSlots(sizes map[*Buffer]int) map[*Buffer]*Buffer {
	type span struct{ start, end int }
	spans := make(map[*Buffer][]span, len(sizes))
	eligible := make(map[*Buffer]bool, len(sizes))
	for k := range sizes {
		if k != p.Lexical {
			eligible[k] = true
		}
	}
	// Only consider the target. A predictor may retain an intermediate
	// across the split between loading its history and making a proposal.
	if p.Draft != nil {
		for _, op := range p.Draft.Steps {
			for _, v := range []*Buffer{op.Dst, op.X, op.Y, op.W} {
				delete(eligible, v)
			}
		}
	}
	for i, op := range p.Steps {
		if eligible[op.Dst] {
			switch op.Kind {
			case "project", "rms", "m_norm", "m_read", "m_qkv", "route", "m_route",
				"expert_in", "expert_out", "score", "softmax", "mix", "rope4", "gate4",
				"gate", "gated_rms", "mix_streams", "shared", "silu", "m_sqrelu", "ple",
				"add", "l2", "decay":
				// Writing a new value ends the previous lifetime. In-place
				// operations extend the existing one through their last use.
				if op.Dst != op.X && op.Dst != op.Y && op.Dst != op.W {
					spans[op.Dst] = append(spans[op.Dst], span{i, i})
				}
			default:
				// Partial writes, state and implicit reads such as inject.
				delete(eligible, op.Dst)
			}
		}
		for _, v := range []*Buffer{op.Dst, op.X, op.Y, op.W} {
			if !eligible[v] {
				continue
			}
			a := spans[v]
			if len(a) == 0 {
				delete(eligible, v)
				continue
			}
			a[len(a)-1].end = i
		}
	}
	var candidates []*Buffer
	for _, v := range p.Buffers {
		if eligible[v] && len(spans[v]) > 0 {
			candidates = append(candidates, v)
		}
	}
	// Largest first so each slot's first buffer sets its capacity.
	slices.SortStableFunc(candidates, func(a, b *Buffer) int { return cmp.Compare(sizes[b], sizes[a]) })
	type slot struct {
		owner *Buffer
		used  []bool
	}
	var slots []slot
	owner := make(map[*Buffer]*Buffer)
	// A fused launch can consume up to four adjacent graph steps.
	// For example, block selection leaves an index list for the mix.
	const guard = 3
	for _, v := range candidates {
		var s *slot
	find:
		for i := len(slots) - 1; i >= 0; i-- {
			for _, r := range spans[v] {
				if slices.Contains(slots[i].used[r.start:r.end+1], true) {
					continue find
				}
			}
			s = &slots[i]
			break
		}
		if s == nil {
			slots = append(slots, slot{v, make([]bool, len(p.Steps))})
			s = &slots[len(slots)-1]
		}
		for _, r := range spans[v] {
			for j := max(0, r.start-guard); j <= min(len(s.used)-1, r.end+guard); j++ {
				s.used[j] = true
			}
		}
		owner[v] = s.owner
	}
	return owner
}

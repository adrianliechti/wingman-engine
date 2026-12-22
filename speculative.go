package engine

import (
	"context"
	"errors"

	"github.com/adrianliechti/wingman-engine/pkg/model/qwen"
)

// Speculation counts proposed tokens, matching target draws and target
// verification calls. The sampled correction or bonus is never a draft.
type Speculation struct {
	Proposed, Accepted, Verifications int
}

type predictor interface {
	propose(ctx context.Context, prefix []int, token, count int) ([]int, error)
	verify(ctx context.Context, ids []int, pos int) ([]float32, error)
	commit(used, written int) error
}

type treePredictor interface {
	verifyTree(ctx context.Context, token, pos, n int) (ids []int, parents []uint8, scores []float32, err error)
	keepPath(pos int, path []uint8) error
}

func draftLength(c config, opt Options) (int, error) {
	if opt.DraftTree && (opt.DFlash2 == "" || c.Muse == nil || (opt.Backend != "cuda" && opt.Backend != "metal") ||
		c.Dim != 128 || c.Heads != c.KVHeads*16) {
		return 0, errors.New("draft tree requires CUDA or Metal and Muse DFlash-2 with 16 query heads per 128-wide KV head")
	}
	if opt.MTP && opt.DFlash2 != "" {
		return 0, errors.New("choose one of MTP and DFlash-2")
	}
	if !opt.MTP && opt.DFlash2 == "" {
		if opt.DraftTokens != 0 {
			return 0, errors.New("draft tokens require MTP or DFlash-2")
		}
		return 0, nil
	}
	if opt.Backend != "cuda" && opt.Backend != "metal" {
		return 0, errors.New("speculative decoding requires the CUDA or Metal backend")
	}
	if opt.MTP && c.Q4 == nil && c.M5 == nil && c.Ink == nil {
		return 0, errors.New("MTP requires Qwen4, Mistral 5 or Inkling")
	}
	if opt.DFlash2 != "" && c.Muse == nil {
		return 0, errors.New("DFlash-2 requires Muse Glimmer")
	}
	n := opt.DraftTokens
	if opt.MTP && c.Ink != nil {
		if c.Ink.MTP == nil || c.Ink.MTP.Block != 8 {
			return 0, errors.New("missing or unsupported Inkling DSpark configuration")
		}
		if n == 0 {
			n = 3
			if opt.Backend == "cuda" {
				n = 1
			}
		}
		if n < 1 || n >= c.Ink.MTP.Block {
			return 0, errors.New("Inkling DSpark supports 1 to 7 draft tokens")
		}
		return n, nil
	}
	if opt.MTP && c.Q4 != nil {
		if n < 0 || n > qwen.MaxDraftTokens {
			return 0, errors.New("Qwen4 MTP supports 1 to 3 draft tokens")
		}
		return max(n, 1), nil
	}
	if opt.MTP {
		if n < 0 || n > 1 {
			return 0, errors.New("Mistral MTP supports one draft token")
		}
		return 1, nil
	}
	if n == 0 {
		// Include the anchor in the projection tile. Metal can verify
		// eight rows together. CUDA integer MMA covers up to sixteen.
		n = 3
		if opt.Backend == "metal" {
			n = 7
		} else if opt.DraftTree && !c.Muse.NVFP4 {
			n = 11
		}
	}
	if n < 1 || n > 15 {
		return 0, errors.New("DFlash-2 requires 1 to 15 draft tokens")
	}
	return n, nil
}

func (e *Engine) isEnd(id int, piece string) bool {
	if e.cfg.Gemma != nil && e.cfg.Gemma.Chat && (piece == "<turn|>" || piece == "<|tool_response>") {
		return true
	}
	return id == e.cfg.EOS || e.cfg.Q4 != nil && (piece == "<|im_end|>" || piece == "<|endoftext|>") || e.cfg.Muse != nil && piece == "<|eot|>"
}

// Verify the last emitted token and the proposals in one target call.
// Draw once from the target at each committed position, just as ordinary
// decoding does. A mismatch consumes the correct target token immediately.
// Unused speculative rows consume no randomness.
func (e *Engine) speculate(ctx context.Context, last, remaining int, draw func([]float32) int, stats *Speculation) ([]int, error) {
	p := e.run.(predictor)
	n := min(e.draftTokens, remaining-1)
	e.protectWindow(n + 1)
	var ids []int
	var parents []uint8
	var scores []float32
	var err error
	tree, ok := p.(treePredictor)
	// Grouped GPU attention starts at position 64. Keep a
	// chain across that boundary to match the single-token reductions.
	if ok && e.draftTree && len(e.prefix) >= 64 && n > 1 {
		ids, parents, scores, err = tree.verifyTree(ctx, last, len(e.prefix), n)
	} else {
		var guesses []int
		guesses, err = p.propose(ctx, e.prefix, last, n)
		if err != nil {
			return nil, err
		}
		ids = append([]int{last}, guesses...)
		scores, err = p.verify(ctx, ids, len(e.prefix))
	}
	if err != nil {
		return nil, err
	}
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	stats.Proposed += len(ids) - 1
	stats.Verifications++
	out := make([]int, 0, len(ids))
	var path []uint8
	if parents != nil {
		path = make([]uint8, 0, len(ids))
	}
	for i := 0; i < len(ids); {
		if parents != nil {
			path = append(path, uint8(i))
		}
		id := draw(scores[i*e.cfg.Vocab : (i+1)*e.cfg.Vocab])
		if id < 0 {
			return nil, errors.New("non-finite target logits")
		}
		out = append(out, id)
		next := i + 1
		if parents != nil {
			for next < len(ids) && (int(parents[next]) != i || ids[next] != id) {
				next++
			}
		}
		if next == len(ids) || id != ids[next] {
			break
		}
		i = next
		stats.Accepted++
		if e.isEnd(id, e.tok.Piece(id)) {
			break
		}
	}
	if parents != nil {
		if err = tree.keepPath(len(e.prefix), path); err != nil {
			return nil, err
		}
		for i, row := range path {
			ids[i] = ids[row]
		}
	}
	if err = p.commit(len(out), len(ids)); err != nil {
		return nil, err
	}
	e.record(ids[:len(out)], len(ids))
	return out, nil
}

// Restrict only the predictor head for text using the early BPE merges.
// As in ds4's Qwen4 policy, two uncommon tokens in the last 32 restore
// the full vocabulary. Target verification always scores every token.
func proposalRows(limit, special, vocab int, prefix []int, last int) int {
	if limit <= 0 || limit >= vocab {
		return vocab
	}
	uncommon := 0
	for i := 0; i < 32; i++ {
		if last >= limit && last < special {
			uncommon++
			if uncommon == 2 {
				return vocab
			}
		}
		if i >= len(prefix) {
			break
		}
		last = prefix[len(prefix)-1-i]
	}
	return limit
}

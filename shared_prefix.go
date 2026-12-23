package engine

import (
	"bytes"
	"context"
	"slices"
	"time"

	"github.com/adrianliechti/wingman-engine/internal/graph"
)

func commonTokens(a, b []int) int {
	i := 0
	for i < min(len(a), len(b)) && a[i] == b[i] {
		i++
	}
	return i
}

func (e *Engine) recurrent() bool {
	return e.cfg.Ink != nil || e.cfg.Q4 != nil || e.cfg.M5 != nil
}

// A donor may offer its marked prompt or an earlier checkpoint. Generated
// tokens, speculative rows, and text beyond explicit markers stay private.
// Pure attention can branch at an arbitrary live text row. A recurrent
// decoder also needs a matching state snapshot at the branch point.
func (e *Engine) sharedPoint(s *session, ids []int, minimum int) promptCheckpoint {
	limit := min(len(ids), s.savedAt)
	if s.reuseLimit > 0 {
		limit = min(limit, s.reuseLimit)
	}
	if limit <= minimum {
		return promptCheckpoint{}
	}
	n := commonTokens(ids[:limit], s.prefix)
	if n <= minimum {
		return promptCheckpoint{}
	}
	var point promptCheckpoint
	if len(s.points) > 0 {
		for i := len(s.points) - 1; i >= 0; i-- {
			if p := s.points[i]; p.at <= n {
				point = p
				break
			}
		}
	} else if n == s.savedAt && (n >= s.rewindFloor || s.savedWindow) {
		point = promptCheckpoint{at: n, logits: s.promptLogits}
	}
	if !e.recurrent() && s.mediaKey == ([32]byte{}) {
		// An unsaved boundary still needs its logits.
		if n == len(ids) {
			n--
		}
		if n > point.at && n >= s.rewindFloor {
			point = promptCheckpoint{at: n}
		}
	}
	return point
}

// Only idle sessions can donate. The executor lock keeps the selected
// history alive until all device copies and mappings have completed.
func (e *Engine) sharePrefix(ctx context.Context, ids []int) (int, int64, error) {
	now := time.Now()
	best := len(e.prefix)
	var donor *cachedSession
	var point promptCheckpoint
	for i := len(e.sessions.idle) - 1; i >= 0; i-- {
		s := &e.sessions.idle[i]
		if s.cacheKey == e.cacheKey || s.mediaKey != e.mediaKey || !now.Before(s.expires) {
			continue
		}
		p := e.sharedPoint(&s.session, ids, best)
		if p.at > best {
			donor, point, best = s, p, p.at
			if best == len(ids) {
				break
			}
		}
	}
	if donor == nil {
		return 0, 0, nil
	}
	exact := best == len(ids)
	ids = ids[:best]
	src := graph.PrefixSource{
		Session: donor.state, Tokens: ids,
		External:    len(donor.points) > 0 && point.logits != nil,
		SavedWindow: best < donor.rewindFloor,
	}
	shared, err := e.run.CopyPrefix(ctx, src)
	if err == nil && src.External {
		err = e.run.LoadHistory(ctx, bytes.NewReader(point.state), ids, false)
	}
	if err != nil {
		// A failed optional copy can leave the recipient partly overwritten.
		// Discard its metadata and prefill normally from position zero.
		e.session = session{cacheKey: e.cacheKey, mediaKey: e.mediaKey}
		return 0, 0, ctx.Err()
	}
	e.session = session{cacheKey: e.cacheKey, mediaKey: e.mediaKey, prefix: slices.Clone(ids)}
	if src.External {
		// Published host snapshots are immutable. Keep the matching one on
		// this branch, even if the source is immediately evicted.
		e.points = []promptCheckpoint{point}
		e.promptLogits, e.savedAt, e.rewindFloor = point.logits, best, point.floor
	} else {
		// Only the visible rows of a sliding window were copied.
		if e.slots > 0 && e.slots < e.limit && best >= e.window {
			e.rewindFloor = best
		}
		// A longer prompt will replace the one on-device checkpoint
		// immediately after prefill. Avoid copying recurrent state twice.
		if exact {
			if err := e.savePrompt(ctx, point.logits); err != nil {
				return 0, 0, err
			}
		}
	}
	return best, shared, nil
}

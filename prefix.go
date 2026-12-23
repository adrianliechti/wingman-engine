package engine

import (
	"bytes"
	"context"
	"errors"
	"slices"
	"time"
	"unicode/utf8"
)

type promptCheckpoint struct {
	at, floor int
	logits    []float32
	state     []byte
}

func (e *Engine) savePrompt(ctx context.Context, logits []float32) error {
	n := len(e.prefix)
	if e.checkpoints > 1 {
		// Linear KV and predictor taps before n are immutable on this
		// branch. Only mutable state and the boundary logits need copies.
		state := bytes.NewBuffer(make([]byte, 0, e.run.HistoryBytes(n, false)))
		if err := e.run.SaveHistory(ctx, state, n, false); err != nil {
			return err
		}
		if len(e.points) == e.checkpoints {
			e.points = slices.Delete(e.points, 0, 1)
		}
		e.promptLogits = slices.Clone(logits)
		e.points = append(e.points, promptCheckpoint{n, e.rewindFloor, e.promptLogits, state.Bytes()})
	} else {
		if err := e.run.Checkpoint(true); err != nil {
			return err
		}
		e.promptLogits = append(e.promptLogits[:0], logits...)
	}
	e.savedAt, e.savedWindow = n, false
	return nil
}

func (e *Engine) resume(ctx context.Context, ids []int) (int, error) {
	if len(ids) == 0 {
		return 0, nil
	}
	shared := 0
	for shared < min(len(ids), len(e.prefix)) && ids[shared] == e.prefix[shared] {
		shared++
	}
	if e.reuseLimit > 0 {
		shared = min(shared, e.reuseLimit)
	}
	if e.checkpoints > 1 {
		// An edit invalidates all later checkpoints because their linear
		// KV rows will be overwritten by the new branch.
		n := len(e.points)
		for n > 0 && e.points[n-1].at > shared {
			n--
		}
		e.points = slices.Delete(e.points, n, len(e.points))
		e.savedAt, e.promptLogits = 0, nil
		if n > 0 {
			p := e.points[n-1]
			e.savedAt, e.promptLogits = p.at, p.logits
		}
	}
	// Other than the prompt boundary, recompute the last row for its logits.
	if shared == len(ids) && shared != e.savedAt {
		shared--
	}
	recurrent := e.cfg.Ink != nil || e.cfg.Q4 != nil || e.cfg.M5 != nil
	if e.checkpoints > 1 && (shared < e.rewindFloor || recurrent && shared != len(e.prefix)) {
		shared = 0
		if len(e.points) > 0 {
			p := e.points[len(e.points)-1]
			if err := e.run.LoadHistory(ctx, bytes.NewReader(p.state), e.prefix[:p.at], false); err != nil {
				return 0, err
			}
			shared, e.rewindFloor = p.at, p.floor
		}
	} else if recurrent && shared != len(e.prefix) {
		// An arbitrary KV prefix does not restore a recurrent decoder.
		if e.savedAt > 0 && shared >= e.savedAt {
			if err := e.run.Checkpoint(false); err != nil {
				return 0, err
			}
			shared = e.savedAt
		} else {
			shared = 0
		}
	}
	// A ring may have evicted keys needed by a much earlier branch. Keep
	// the high-water mark even when the user rewinds more than once.
	if shared < e.rewindFloor {
		if e.savedWindow && shared >= e.savedAt && e.run.WindowCheckpoint(false) {
			// Linear KV has never been overwritten before this boundary.
			// Restore only the matching window and re-evaluate the suffix.
			shared, e.rewindFloor = e.savedAt, e.savedAt
		} else {
			shared = 0
		}
	}
	if shared == 0 {
		e.rewindFloor = 0
	}
	if shared < e.savedAt {
		e.savedAt = 0
		e.savedWindow = false
	}
	e.prefix = e.prefix[:shared]
	return shared, nil
}

func (e *Engine) prefill(ctx context.Context, ids []int, mark int, textOnly bool, ttl time.Duration, usage *Chunk, turn *generation) ([]float32, error) {
	advance := e.advance
	// Keep media prompts intact. Bidirectional attention can span all the
	// patches of one image, even when the text quantum is much smaller.
	if turn != nil && textOnly {
		turn.promptLeft = e.scheduler.nextQuantum()
		advance = turn.prefill
	}
	shared := len(e.prefix)
	if e.interval > 0 && mark > shared && textOnly {
		// Only materialize boundaries that will survive the prompt.
		last := (mark - 1) / e.interval
		for i := max(shared/e.interval+1, last-e.checkpoints+2); i <= last; i++ {
			end := i * e.interval
			if _, err := advance(ctx, ids[shared:end], true); err != nil {
				return nil, err
			}
			shared = end
		}
	}
	var logits []float32
	if mark > 0 {
		var err error
		logits, err = advance(ctx, ids[shared:mark], true)
		if err != nil {
			return nil, err
		}
		if e.disk != nil {
			usage.DiskWriteBytes = e.persistDisk(ctx, ttl, usage.CacheWriteTokens == 0)
		}
	}
	if mark < len(ids) {
		return advance(ctx, ids[mark:], false)
	}
	return logits, ctx.Err()
}

func (e *Engine) advance(ctx context.Context, input []int, prompt bool) ([]float32, error) {
	if len(input) == 0 {
		// Sampling with temperature mutates its input.
		return slices.Clone(e.promptLogits), nil
	}
	if !prompt {
		e.protectWindow(len(input))
	}
	logits, err := e.run.Forward(ctx, input, len(e.prefix))
	if err != nil {
		return nil, err
	}
	e.record(input, len(input))
	if prompt {
		if err := e.savePrompt(ctx, logits); err != nil {
			return nil, err
		}
	}
	return logits, nil
}

// CacheControl selects an in-memory conversation by Key. An empty key
// selects the default conversation. All reuse requires matching tokens. Explicit
// mode saves through a one-based message number, optionally stopping at a
// byte offset in its text. With no marker, explicit mode bypasses the cache.
type CacheControl struct {
	Key                         string
	TTL                         time.Duration
	Explicit                    bool
	ThroughMessage, ThroughByte int
	ThroughPart                 int // one-based boundary for a message with Parts
}

func (e *Engine) breakpoint(r Request, ids []int) (int, error) {
	c := r.Cache
	if c.TTL < 0 {
		return 0, errors.New("negative cache lifetime")
	}
	if !c.Explicit {
		return len(ids), nil
	}
	if c.ThroughMessage == 0 && c.ThroughByte == 0 && c.ThroughPart == 0 {
		return 0, nil
	}
	if c.ThroughMessage < 1 || c.ThroughMessage > len(r.Messages) {
		return 0, errors.New("invalid cache message boundary")
	}
	msgs := slices.Clone(r.Messages[:c.ThroughMessage])
	last := &msgs[len(msgs)-1]
	if c.ThroughPart != 0 {
		if c.ThroughPart < 1 || c.ThroughPart > len(last.Parts) || c.ThroughByte != 0 {
			return 0, errors.New("invalid cache part boundary")
		}
		last.Parts = last.Parts[:c.ThroughPart]
	}
	if c.ThroughByte != 0 {
		if c.ThroughByte < 0 || c.ThroughByte > len(last.Text) || !utf8.ValidString(last.Text[:c.ThroughByte]) {
			return 0, errors.New("invalid cache text boundary")
		}
		last.Text = last.Text[:c.ThroughByte]
		// Assistant invocations are rendered after the text. A text marker
		// must not extend reuse to calls that follow it in the same message.
		last.ToolCalls = nil
	}
	prefix, err := e.chat(msgs, r.Tools, r.effort(), false, nil)
	if err != nil {
		return 0, err
	}
	// A boundary can cut across a BPE merge. Cache only whole matching
	// tokens from the actual full prompt, never tokens from the probe.
	n := 0
	for n < min(len(prefix), len(ids)) && prefix[n] == ids[n] {
		n++
	}
	return n, nil
}

func (e *Engine) rewindAfter(written int) int {
	end := len(e.prefix) + written
	if e.slots > 0 && end > e.slots {
		return max(e.rewindFloor, end-e.slots+e.window-1)
	}
	return e.rewindFloor
}

// Only copy sliding KV when the next write would first evict
// history needed to retry this prompt. Short replies incur no copy.
func (e *Engine) protectWindow(written int) {
	if e.checkpoints <= 1 && (e.cfg.Muse != nil || e.cfg.Gemma != nil) && e.savedAt > 0 && !e.savedWindow &&
		e.rewindFloor <= e.savedAt && e.rewindAfter(written) > e.savedAt {
		e.savedWindow = e.run.WindowCheckpoint(true)
	}
}

// Verification may write a few more sliding KV slots than it commits.
// Remember the actual high-water mark across retries and branch changes.
func (e *Engine) record(accepted []int, written int) {
	e.rewindFloor = e.rewindAfter(written)
	e.prefix = append(e.prefix, accepted...)
}

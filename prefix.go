package engine

import (
	"context"
	"errors"
	"slices"
	"time"
	"unicode/utf8"
)

// The live cache represents the current conversation. A single checkpoint
// at the end of the last prompt lets an agent retry or rewrite the response
// (for example, after serializing tool arguments) without replaying the prompt.
func (e *Engine) resetPrefix() {
	e.mediaKey = [32]byte{}
	e.prefix = nil
	e.reuseLimit = 0
	e.promptLogits = nil
	e.savedAt, e.rewindFloor = 0, 0
	e.savedWindow = false
}

func (e *Engine) resume(ids []int) (int, error) {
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
	// Other than the prompt boundary, recompute the last row for its logits.
	if shared == len(ids) && shared != e.savedAt {
		shared--
	}
	if (e.cfg.Ink != nil || e.cfg.Q4 != nil || e.cfg.M5 != nil) && shared != len(e.prefix) {
		// An arbitrary KV prefix does not restore a recurrent decoder.
		if e.savedAt > 0 && shared >= e.savedAt {
			if err := e.run.checkpoint(false); err != nil {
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
		if e.savedWindow && shared >= e.savedAt && e.run.windowCheckpoint(false) {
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

func (e *Engine) advance(ctx context.Context, input []int, prompt bool) ([]float32, error) {
	if len(input) == 0 {
		// Sampling with temperature mutates its input.
		return slices.Clone(e.promptLogits), nil
	}
	if !prompt {
		e.protectWindow(len(input))
	}
	logits, err := e.run.forward(ctx, input, len(e.prefix))
	if err != nil {
		return nil, err
	}
	e.record(input, len(input))
	if prompt {
		if err := e.run.checkpoint(true); err != nil {
			return nil, err
		}
		e.promptLogits = append(e.promptLogits[:0], logits...)
		e.savedAt = len(e.prefix)
		e.savedWindow = false
	}
	return logits, nil
}

// CacheControl scopes reuse to a single in-memory conversation. Explicit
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
	if (e.cfg.Muse != nil || e.cfg.Gemma != nil) && e.savedAt > 0 && !e.savedWindow &&
		e.rewindFloor <= e.savedAt && e.rewindAfter(written) > e.savedAt {
		e.savedWindow = e.run.windowCheckpoint(true)
	}
}

// Verification may write a few more sliding KV slots than it commits.
// Remember the actual high-water mark across retries and branch changes.
func (e *Engine) record(accepted []int, written int) {
	e.rewindFloor = e.rewindAfter(written)
	e.prefix = append(e.prefix, accepted...)
}

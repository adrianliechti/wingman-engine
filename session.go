package engine

import (
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/adrianliechti/wingman-engine/internal/graph"
)

// A session tracks the tokens represented by the bound decoder history.
// The checkpoint at savedAt also lets an agent retry an edited response.
type session struct {
	cacheKey     string
	media        []mediaKey // images in the latest prompt, by position
	expires      time.Time
	prefix       []int
	promptLogits []float32
	points       []promptCheckpoint
	reuseLimit   int
	savedAt      int
	savedWindow  bool
	rewindFloor  int
}

func (s *session) resetPrefix() { *s = session{} }

func (s *session) bytes(state graph.Session) int64 {
	n := state.Bytes() + int64(cap(s.prefix))*(strconv.IntSize/8) + int64(cap(s.promptLogits))*4 + int64(cap(s.media))*40 + int64(len(s.cacheKey))
	for _, p := range s.points {
		n += int64(cap(p.state))
		if p.at != s.savedAt { // The newest point owns promptLogits.
			n += int64(cap(p.logits)) * 4
		}
	}
	return n
}

type cachedSession struct {
	session
	state graph.Session
	size  int64
}

// The active session is part of the base model allocation. The budget
// covers only idle sessions, ordered from least to most recently used.
// All access, including eviction and shutdown, is under the engine slot.
type sessionCache struct {
	budget, used           int64
	evictions, expirations uint64
	idle                   []cachedSession
}

func (c *sessionCache) close() {
	for _, s := range c.idle {
		s.state.Close()
	}
	c.idle = nil
	c.budget, c.used = 0, 0
}

func (c *sessionCache) remove(i int) cachedSession {
	s := c.idle[i]
	c.used -= s.size
	c.idle = slices.Delete(c.idle, i, i+1)
	return s
}

func (e *Engine) beginSession(key string, mark int) {
	now := time.Now()
	c := &e.sessions
	if len(e.prefix) > 0 && !now.Before(e.expires) {
		c.expirations++
	}
	if c.budget > 0 {
		c.idle = slices.DeleteFunc(c.idle, func(s cachedSession) bool {
			if now.Before(s.expires) {
				return false
			}
			s.state.Close()
			c.used -= s.size
			c.expirations++
			return true
		})
		if key != e.cacheKey || len(e.prefix) == 0 {
			e.switchSession(key, now)
		}
	}
	if mark == 0 || key != e.cacheKey || !now.Before(e.expires) {
		e.resetPrefix()
		e.cacheKey = strings.Clone(key)
	}
}

func (e *Engine) endSession(ttl time.Duration, mark int) {
	if mark == 0 {
		e.resetPrefix()
		return
	}
	e.expires = time.Now().Add(cacheLifetime(ttl))
}

func cacheLifetime(ttl time.Duration) time.Duration {
	if ttl == 0 {
		return 30 * time.Minute
	}
	return ttl
}

func (c *sessionCache) take(key string) cachedSession {
	for i := range c.idle {
		if c.idle[i].cacheKey == key {
			return c.remove(i)
		}
	}
	return cachedSession{}
}

func (c *sessionCache) makeRoom(size int64, reuse *graph.Session) {
	for size > c.budget-c.used {
		old := c.remove(0)
		c.evictions++
		if reuse != nil && *reuse == nil {
			// A cold forward at position zero initializes this history.
			*reuse = old.state
		} else {
			old.state.Close()
		}
	}
}

func (c *sessionCache) add(s cachedSession) {
	c.idle = append(c.idle, s)
	c.used += s.size
}

func (e *Engine) switchSession(key string, now time.Time) {
	c := &e.sessions
	// Take the requested history out of the budget first. A single idle
	// slot is enough to switch back and forth without any allocations.
	next := c.take(key)
	current := e.run.Session()
	size := e.bytes(current)
	keep := len(e.prefix) > 0 && now.Before(e.expires) && size <= c.budget
	if len(e.prefix) > 0 && now.Before(e.expires) && size > c.budget {
		c.evictions++
	}
	if keep {
		c.makeRoom(size, &next.state)
		if next.state == nil {
			var err error
			next.state, err = e.run.NewSession()
			if err != nil {
				// Optional retention must never prevent a cold request.
				c.evictions++
				return
			}
		}
		c.add(cachedSession{e.session, current, size})
	} else if next.state == nil {
		return
	}
	e.run.BindSession(next.state)
	e.session = next.session
	if !keep {
		current.Close()
	}
}

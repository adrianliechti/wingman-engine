package grammar

import (
	"encoding/json"
	"strings"
)

// The stack and the lists of keys already used in an object are persistent.
// Testing a token copies a cursor, never the generated document. In particular
// an invalid suffix of a multi-byte token cannot commit its valid prefix.
type container struct {
	parent                *container
	rule                  *Rule
	keys                  *member
	count, missing, depth int
	array                 bool
}

type member struct {
	name string
	prev *member
}

func (c *container) available(name string, f field) bool {
	if c.count == 0 && c.rule.first != "" && name != c.rule.first {
		return false
	}
	if c.missing == c.rule.maxProperties-c.count && !f.required {
		return false
	}
	for k := c.keys; k != nil; k = k.prev {
		if k.name == name {
			return false
		}
	}
	return true
}

type phase uint8

const (
	value phase = iota
	literal
	keyOrEnd
	keyRequired
	keyString
	colon
	arrayOrEnd
	stringValue
	numberValue
	after
)

type cursor struct {
	top    *container
	want   *Rule
	phase  phase
	rest   string
	key    []byte
	str    jsonString
	num    jsonNumber
	spaces int
}

type Decoder struct {
	active []cursor
	work   [2][]cursor
	seen   map[boundary]bool
}

// Alternative schemas for a value may overlap. Once that value is
// complete, paths with the same enclosing container are equivalent.
type boundary struct {
	top   container
	phase phase
}

func New(r *Rule) *Decoder { return &Decoder{active: []cursor{{want: r}}} }

// Allows checks the complete token, including any delimiters and additional
// fields in the same token. Push commits the token only when it is accepted.
func (d *Decoder) Allows(piece string) bool { return d.match(piece, false) }
func (d *Decoder) Push(piece string) bool   { return d.match(piece, true) }

func (d *Decoder) match(piece string, commit bool) bool {
	if piece == "" {
		return false
	}
	states := d.active
	for i := 0; i < len(piece); i++ {
		next := d.work[i%2][:0]
		for _, s := range states {
			s.consume(piece[i], &next)
		}
		if len(next) == 0 {
			return false
		}
		if len(next) > 1 {
			clear(d.seen)
			n := 0
			for _, s := range next {
				// Merge before entering the next array item, even when a
				// single token encodes many items. Numbers can finish on ','.
				if s.phase == after || s.phase == keyRequired || s.phase == value {
					k := boundary{phase: s.phase}
					if s.top != nil {
						k.top = *s.top
					}
					if d.seen[k] {
						continue
					}
					if d.seen == nil {
						d.seen = make(map[boundary]bool)
					}
					d.seen[k] = true
				}
				next[n] = s
				n++
			}
			clear(next[n:])
			next = next[:n]
		}
		d.work[i%2] = next
		states = next
	}
	if commit {
		clear(d.active)
		d.active = append(d.active[:0], states...)
	}
	return true
}

// Complete also recognizes an unterminated top-level number. Such a number
// can still accept more digits or a model end token.
func (d *Decoder) Complete() bool {
	for _, s := range d.active {
		if s.top == nil && (s.phase == after || s.phase == numberValue && s.num.complete(s.want)) {
			return true
		}
	}
	return false
}

func (d *Decoder) Done() bool {
	for _, s := range d.active {
		if s.top != nil || s.phase != after {
			return false
		}
	}
	return true
}

// PlainString permits a fast path for whole UTF-8 tokens with no escapes,
// quotes or control bytes. Only an unbounded string can skip length checks.
func (d *Decoder) PlainString() bool {
	for _, s := range d.active {
		if s.phase == stringValue && s.str.plain() && s.want.maxLength == maxInt {
			return true
		}
	}
	return false
}

func (s cursor) consume(b byte, out *[]cursor) {
	for {
		if s.phase != literal && s.phase != keyString && s.phase != stringValue && s.phase != numberValue && space(b) {
			if s.spaces >= 16 {
				return
			}
			s.spaces++
			break
		}
		s.spaces = 0
		switch s.phase {
		case value:
			if len(s.want.choices) > 0 {
				for _, r := range s.want.choices {
					s.want = r
					s.consume(b, out)
				}
				return
			}
			if s.want.literal != "" {
				s.phase, s.rest = literal, s.want.literal
				continue
			}
			k := s.want.kinds
			switch {
			case b == '{' && k&object != 0, b == '[' && k&array != 0:
				depth := 1
				if s.top != nil {
					depth = s.top.depth + 1
				}
				if depth > maxDepth {
					return
				}
				s.top = &container{parent: s.top, rule: s.want, depth: depth, missing: s.want.required, array: b == '['}
				if b == '[' {
					s.phase = arrayOrEnd
				} else {
					s.phase = keyOrEnd
				}
			case b == '"' && k&text != 0:
				s.phase, s.str = stringValue, jsonString{}
			case b == 't' && k&boolean != 0:
				s.phase, s.rest = literal, "rue"
			case b == 'f' && k&boolean != 0:
				s.phase, s.rest = literal, "alse"
			case b == 'n' && k&null != 0:
				s.phase, s.rest = literal, "ull"
			case (b == '-' || digit(b)) && k&(integer|number) != 0:
				s.phase, s.num = numberValue, jsonNumber{}
				continue
			default:
				return
			}
		case literal:
			if b != s.rest[0] {
				return
			}
			s.rest = s.rest[1:]
			if s.rest == "" {
				s.phase = after
			}
		case stringValue:
			end, ok := s.str.read(b, s.want.maxLength)
			if !ok {
				return
			}
			if end {
				if s.str.length < s.want.minLength {
					return
				}
				s.phase = after
			}
		case numberValue:
			if !s.num.read(b, s.want) {
				if !s.num.complete(s.want) || !(space(b) || b == ',' || b == ']' || b == '}') {
					return
				}
				s.phase = after
				continue
			}
		case keyOrEnd, keyRequired:
			if b == '}' && s.phase == keyOrEnd {
				if !s.closeObject() {
					return
				}
			} else if b == '"' && s.top.count < s.top.rule.maxProperties {
				s.str, s.phase, s.key = jsonString{}, keyString, []byte{'"'}
			} else {
				return
			}
		case keyString:
			if !s.readKey(b) {
				return
			}
		case colon:
			if b != ':' {
				return
			}
			s.phase = value
		case arrayOrEnd:
			if b == ']' {
				if s.top.rule.minItems != 0 {
					return
				}
				s.top, s.phase = s.top.parent, after
			} else {
				if !s.nextItem() {
					return
				}
				continue
			}
		case after:
			c := s.top
			switch {
			case c == nil:
				return
			case c.array && b == ']' && c.count >= c.rule.minItems:
				s.top = c.parent
			case !c.array && b == '}':
				if !s.closeObject() {
					return
				}
			case c.array && b == ',':
				if !s.nextItem() {
					return
				}
			case !c.array && b == ',' && c.count < c.rule.maxProperties:
				s.phase = keyRequired
			default:
				return
			}
		}
		break
	}
	*out = append(*out, s)
}

func space(b byte) bool { return b == ' ' || b == '\n' || b == '\r' || b == '\t' }

func (s *cursor) nextItem() bool {
	c := *s.top
	if c.count >= c.rule.maxItems {
		return false
	}
	c.count++
	s.top, s.want, s.phase = &c, c.rule.items, value
	return true
}

func (s *cursor) closeObject() bool {
	if s.top.missing != 0 || s.top.count < s.top.rule.minProperties {
		return false
	}
	s.top, s.phase = s.top.parent, after
	return true
}

func (s *cursor) readKey(b byte) bool {
	top := s.top
	s.key = append(s.key, b)
	if top.rule.extra == nil || top.missing == top.rule.maxProperties-top.count {
		// Closed objects use canonical quoted names, so an undeclared or
		// repeated key is excluded as soon as its prefix is impossible.
		for name, f := range top.rule.fields {
			if strings.HasPrefix(f.quoted, string(s.key)) && top.available(name, f) {
				if len(f.quoted) == len(s.key) {
					s.useKey(name, f)
				}
				return true
			}
		}
		return false
	}
	end, ok := s.str.read(b, maxInt)
	if !ok || !end {
		return ok
	}
	var name string
	if err := json.Unmarshal(s.key, &name); err != nil {
		return false
	}
	f, declared := top.rule.fields[name]
	if !declared {
		f.value = top.rule.extra
	}
	if !top.available(name, f) {
		return false
	}
	s.useKey(name, f)
	return true
}

func (s *cursor) useKey(name string, f field) {
	c := *s.top
	c.keys = &member{name, c.keys}
	c.count++
	if f.required {
		c.missing--
	}
	s.top, s.want, s.phase, s.key = &c, f.value, colon, nil
}

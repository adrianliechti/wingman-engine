package grammar

import "math"

const maxInt = math.MaxInt

// Token boundaries may fall inside UTF-8, an escape or a surrogate pair.
type jsonString struct {
	length int
	utf8   int
	lo, hi byte
	escape bool
	digits int
	code   uint16
	pair   bool
}

func (s *jsonString) plain() bool { return s.utf8 == 0 && !s.escape && s.digits == 0 && !s.pair }

func (s *jsonString) read(b byte, limit int) (end, ok bool) {
	switch {
	case s.utf8 > 0:
		if b < s.lo || b > s.hi {
			return false, false
		}
		s.utf8--
		s.lo, s.hi = 0x80, 0xbf
	case s.digits > 0:
		s.code <<= 4
		switch {
		case digit(b):
			s.code |= uint16(b - '0')
		case b >= 'a' && b <= 'f':
			s.code |= uint16(b - 'a' + 10)
		case b >= 'A' && b <= 'F':
			s.code |= uint16(b - 'A' + 10)
		default:
			return false, false
		}
		s.digits--
		if s.pair && s.digits == 3 && s.code != 0xd {
			return false, false
		}
		if s.digits == 2 && (s.code >= 0xdc && s.code <= 0xdf) != s.pair {
			return false, false
		}
		if s.digits == 0 {
			s.pair = s.code >= 0xd800 && s.code <= 0xdbff
		}
	case s.escape:
		s.escape = false
		if s.pair && b != 'u' {
			return false, false
		}
		switch b {
		case 'u':
			s.digits, s.code = 4, 0
		case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
		default:
			return false, false
		}
	case s.pair:
		if b != '\\' {
			return false, false
		}
		s.escape = true
	case b == '"':
		return true, true
	case b < 0x20 || s.length >= limit:
		return false, false
	default:
		s.length++
		s.lo, s.hi = 0x80, 0xbf
		switch {
		case b == '\\':
			s.escape = true
		case b < 0x80:
		case b >= 0xc2 && b <= 0xdf:
			s.utf8 = 1
		case b >= 0xe0 && b <= 0xef:
			s.utf8 = 2
			if b == 0xe0 {
				s.lo = 0xa0
			} else if b == 0xed {
				s.hi = 0x9f
			}
		case b >= 0xf0 && b <= 0xf4:
			s.utf8 = 3
			if b == 0xf0 {
				s.lo = 0x90
			} else if b == 0xf4 {
				s.hi = 0x8f
			}
		default:
			return false, false
		}
	}
	return false, true
}

type numberPhase uint8

const (
	start numberPhase = iota
	minus
	zero
	whole
	dot
	fraction
	exponent
	sign
	power
)

type jsonNumber struct {
	phase         numberPhase
	value, lo, hi uint64
}

func digit(b byte) bool { return b >= '0' && b <= '9' }

func (n *jsonNumber) complete(r *Rule) bool {
	switch n.phase {
	case zero, whole, fraction, power:
		return !r.bounded || n.value >= n.lo && n.value <= n.hi
	}
	return false
}

func (n *jsonNumber) read(b byte, r *Rule) bool {
	if n.phase == start && r.bounded {
		if b == '-' {
			if r.minimum >= 0 {
				return false
			}
			n.lo, n.hi = uint64(-min(r.maximum, 0)), uint64(-r.minimum)
		} else {
			if r.maximum < 0 {
				return false
			}
			n.lo, n.hi = uint64(max(r.minimum, 0)), uint64(r.maximum)
		}
	}
	switch {
	case b == '-' && n.phase == start:
		n.phase = minus
	case digit(b):
		switch n.phase {
		case start, minus, whole:
			if b == '0' && n.phase != whole {
				n.phase = zero
			} else {
				n.phase = whole
			}
			if r.bounded && !n.add(uint64(b-'0')) {
				return false
			}
		case dot, fraction:
			n.phase = fraction
		case exponent, sign, power:
			n.phase = power
		default:
			return false
		}
	case b == '.' && r.kinds&number != 0 && (n.phase == zero || n.phase == whole):
		n.phase = dot
	case (b == 'e' || b == 'E') && r.kinds&number != 0 && (n.phase == zero || n.phase == whole || n.phase == fraction):
		n.phase = exponent
	case (b == '+' || b == '-') && n.phase == exponent:
		n.phase = sign
	default:
		return false
	}
	return true
}

// Test whether some decimal extension is in range. The lower end can
// safely grow to hi. Saturate the upper end before uint64 overflow.
func (n *jsonNumber) add(v uint64) bool {
	if n.value > n.hi/10 {
		return false
	}
	n.value = n.value*10 + v
	if n.value > n.hi {
		return false
	}
	if n.value == 0 {
		return n.lo == 0
	}
	for a, b := n.value, n.value; ; {
		if b >= n.lo {
			return true
		}
		if a > n.hi/10 {
			return false
		}
		a *= 10
		if b >= n.hi/10 {
			b = n.hi
		} else {
			b = b*10 + 9
		}
	}
}

package tokenizer

import (
	_ "embed"
	"slices"
	"strconv"
	"strings"
	"sync"
)

// The Jina byte-level tokenizers request NFC before pre-tokenization.
// Keep the Unicode tables local so CPU-only builds need no extra runtime.
//
//go:generate python3 testdata/generate_nfc.py
//go:embed testdata/nfc.txt
var normalizationData string

type nfcTables struct {
	class  map[rune]int
	decomp map[rune][]rune
	pairs  map[[2]rune]rune
}

var normalization = sync.OnceValue(func() nfcTables {
	t := nfcTables{make(map[rune]int), make(map[rune][]rune), make(map[[2]rune]rune)}
	for _, line := range strings.Split(normalizationData, "\n") {
		if line == "" || line[0] == '#' {
			continue
		}
		var codes []rune
		for _, field := range strings.Fields(line[1:]) {
			code, err := strconv.ParseInt(field, 16, 32)
			if err != nil {
				panic(err)
			}
			codes = append(codes, rune(code))
		}
		switch line[0] {
		case 'C':
			for _, r := range codes[1:] {
				t.class[r] = int(codes[0])
			}
		case 'D':
			t.decomp[codes[0]] = codes[1:]
		case 'P':
			t.pairs[[2]rune{codes[1], codes[2]}] = codes[0]
		}
	}
	return t
})

func (t nfcTables) compose(a, b rune) rune {
	// Hangul L + V and LV + T. Precomposed syllables can stay intact
	// during decomposition because each component has class zero.
	const l, v, tail, base = 0x1100, 0x1161, 0x11a7, 0xac00
	if l <= a && a < l+19 && v <= b && b < v+21 {
		return base + ((a-l)*21+b-v)*28
	}
	if base <= a && a <= 0xd7a3 && (a-base)%28 == 0 && tail < b && b < tail+28 {
		return a + b - tail
	}
	return t.pairs[[2]rune{a, b}]
}

// Canonical decomposition, stable ordering and blocked composition per
// https://www.unicode.org/reports/tr15/. Use a stable sort even for a long
// sequence of combining marks supplied in reverse canonical order.
func nfc(s string) string {
	if strings.IndexFunc(s, func(r rune) bool { return r >= 0x300 }) < 0 {
		return s
	}
	t := normalization()
	var text []rune
	for _, r := range s {
		if d := t.decomp[r]; d != nil {
			text = append(text, d...)
		} else {
			text = append(text, r)
		}
	}
	for i := 0; i < len(text); {
		if t.class[text[i]] == 0 {
			i++
			continue
		}
		start := i
		for i < len(text) && t.class[text[i]] != 0 {
			i++
		}
		slices.SortStableFunc(text[start:i], func(a, b rune) int { return t.class[a] - t.class[b] })
	}
	out := text[:0]
	starter, last := -1, 0
	for _, r := range text {
		class := t.class[r]
		if starter >= 0 && (last == 0 || last < class) {
			if c := t.compose(out[starter], r); c != 0 {
				out[starter] = c
				continue
			}
		}
		if class == 0 {
			starter = len(out)
		}
		out = append(out, r)
		last = class
	}
	return string(out)
}

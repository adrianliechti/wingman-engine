package tokenizer

import (
	"regexp"
	"unicode"
	"unicode/utf8"
)

// The ordered alternatives in the o200k split separate case transitions,
// attach contractions and group digits in triples.
const (
	prefix      = `[^\r\n\pL\pN]?`
	upper       = `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\pM]`
	lower       = `[\p{Ll}\p{Lm}\p{Lo}\pM]`
	contraction = `(?i:'s|'t|'re|'ve|'m|'ll|'d)?`
	space       = `\pZ\t-\r\x{85}`
)

// Tekken v7 splits every digit, including non-ASCII decimal digits.
var TekkenSplit = wordSplitter(false, `\pN`)

func WordSplitter(withContractions bool) func(string) int {
	return wordSplitter(withContractions, `\pN{1,3}`)
}

func wordSplitter(withContractions bool, digits string) func(string) int {
	suffix := ""
	if withContractions {
		suffix = contraction
	}
	words := regexp.MustCompile(`^(?:` + prefix + upper + "*" + lower + "+" + suffix + "|" + prefix + upper + "+" + lower + "*" + suffix +
		`|` + digits + `| ?[^` + space + `\pL\pN]+[\r\n/]*|[` + space + `]*[\r\n]+)`)

	return withSpaces(words)
}

func withSpaces(words *regexp.Regexp) func(string) int {
	return func(s string) int {
		if m := words.FindStringIndex(s); m != nil {
			return m[1]
		}
		// The lookahead in the whitespace rule leaves one space for the next word.
		_, n := utf8.DecodeRuneInString(s)
		last := 0
		for i, ch := range s {
			if !unicode.IsSpace(ch) {
				return max(n, last)
			}
			last = i
		}
		return len(s)
	}
}

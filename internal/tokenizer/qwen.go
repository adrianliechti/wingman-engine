// Package tokenizer implements the BPE variants used by local text models.
package tokenizer

import (
	"container/heap"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"unicode"
	"unicode/utf8"
)

type pair struct{ a, b int }
type merge struct{ rank, id int }
type BPE struct {
	Split  func(string) int
	nfc    bool
	bytes  [256]int
	chars  map[rune]int // Gemma starts from Unicode characters with byte fallback
	rules  map[pair]merge
	whole  map[string]int // optional ignore_merges lookup for an entire pre-token
	pieces []string
	Added  map[string]int
}

func Load(file string, vocabSize int) (*BPE, error) {
	return load(file, vocabSize, byteLevel)
}

type variant int

const (
	byteLevel variant = iota
	gemmaBPE
	whisperBPE
)

func load(file string, vocabSize int, kind variant) (*BPE, error) {
	gemma := kind == gemmaBPE
	raw, err := os.ReadFile(file)
	if err != nil {
		return nil, err
	}
	var data struct {
		Normalizer struct{ Type string }
		Model      struct {
			Type         string
			Vocab        map[string]int
			Merges       []json.RawMessage
			IgnoreMerges bool `json:"ignore_merges"`
			ByteFallback bool `json:"byte_fallback"`
		}
		Added []struct {
			Content string
			ID      int
		} `json:"added_tokens"`
	}
	if err = json.Unmarshal(raw, &data); err != nil {
		return nil, err
	}
	if data.Model.Type != "BPE" || gemma && !data.Model.ByteFallback {
		return nil, fmt.Errorf("incompatible BPE tokenizer %q", data.Model.Type)
	}
	vocab := data.Model.Vocab
	b := &BPE{Split: split, rules: make(map[pair]merge, len(data.Model.Merges)), pieces: make([]string, vocabSize), Added: map[string]int{}}
	b.nfc = data.Normalizer.Type == "NFC"
	if kind == whisperBPE {
		// Whisper reserves an empty piece immediately before end-of-text.
		// It has no byte representation and cannot participate in merges.
		if vocab[""] != 50256 || len(vocab) != 50257 {
			return nil, fmt.Errorf("invalid Whisper byte vocabulary")
		}
		delete(vocab, "")
		b.Split = gpt2Split
	}
	if gemma {
		err = b.gemmaVocabulary(vocab)
	} else {
		err = b.byteVocabulary(vocab)
	}
	if err != nil {
		return nil, err
	}
	if data.Model.IgnoreMerges {
		b.whole = make(map[string]int, len(vocab))
		for _, id := range vocab {
			b.whole[b.pieces[id]] = id
		}
	}
	for i, raw := range data.Model.Merges {
		var parts []string
		if raw[0] == '"' {
			var s string
			if err = json.Unmarshal(raw, &s); err != nil {
				return nil, err
			}
			parts = strings.Split(s, " ")
		} else if err = json.Unmarshal(raw, &parts); err != nil {
			return nil, err
		}
		if len(parts) != 2 {
			return nil, fmt.Errorf("invalid merge %d", i)
		}
		if err := b.addMerge(vocab, parts[0], parts[1], i); err != nil {
			return nil, err
		}
	}
	for _, a := range data.Added {
		if a.ID < 0 || a.ID >= vocabSize || a.Content == "" {
			return nil, fmt.Errorf("invalid added token %d", a.ID)
		}
		b.pieces[a.ID] = a.Content
		b.Added[a.Content] = a.ID
	}
	return b, nil
}

func (b *BPE) addMerge(vocab map[string]int, left, right string, rank int) error {
	x, ok1 := vocab[left]
	y, ok2 := vocab[right]
	z, ok3 := vocab[left+right]
	if !ok1 || !ok2 || !ok3 {
		return fmt.Errorf("unknown token in merge %d", rank)
	}
	b.rules[pair{x, y}] = merge{rank, z}
	return nil
}

func (b *BPE) byteVocabulary(vocab map[string]int) error {
	// Invert the GPT byte alphabet used by the ByteLevel decoder.
	alphabet := map[rune]byte{}
	extra := rune(256)
	for i := range b.bytes {
		ch := rune(i)
		if i < 33 || (i > 126 && i < 161) || i == 173 {
			ch = extra
			extra++
		}
		alphabet[ch] = byte(i)
		id, ok := vocab[string(ch)]
		if !ok {
			return fmt.Errorf("missing byte %02x", i)
		}
		b.bytes[i] = id
	}
	for s, id := range vocab {
		if id < 0 || id >= len(b.pieces) || b.pieces[id] != "" || s == "" {
			return fmt.Errorf("invalid BPE id %d", id)
		}
		var piece strings.Builder
		for _, r := range s {
			x, ok := alphabet[r]
			if !ok {
				return fmt.Errorf("invalid ByteLevel symbol %q", r)
			}
			piece.WriteByte(x)
		}
		b.pieces[id] = piece.String()
	}
	return nil
}

func (b *BPE) Piece(id int) string { return b.pieces[id] }

// Chat preserves the extra lexical tokens used in function declarations
// and replay. Do not interpret role delimiters from message content.
func (b *BPE) Chat(s string) []int {
	var ids []int
	start := 0
	for i := 0; i < len(s); i++ {
		if s[i] != '<' {
			continue
		}
		for _, tag := range []string{"<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"} {
			if id, ok := b.Added[tag]; ok && strings.HasPrefix(s[i:], tag) {
				ids = append(ids, b.Encode(s[start:i])...)
				ids = append(ids, id)
				start = i + len(tag)
				i = start - 1
				break
			}
		}
	}
	return append(ids, b.Encode(s[start:])...)
}

// Encode encodes ordinary text only. The chat formatter inserts control
// tokens by ID so that literal markers in user text cannot change roles.
func (b *BPE) Encode(s string) []int {
	if b.nfc {
		s = nfc(s)
	}
	if b.chars != nil {
		return b.encodeGemma(s)
	}
	var ids []int
	for s != "" {
		n := b.Split(s)
		ids = b.appendPiece(ids, s[:n])
		s = s[n:]
	}
	return ids
}

func newline(r rune) bool { return r == '\r' || r == '\n' }

// split consumes one match of Qwen's pre-tokenizer, including the
// whitespace lookahead and single-digit rule absent from Go's regexp.
func split(s string) int {
	return splitWord(s, true)
}

// Qwen2Split treats combining marks as non-letters, as in the Qwen3 tokenizer.
func Qwen2Split(s string) int { return splitWord(s, false) }

func splitWord(s string, marks bool) int {
	letter := func(r rune) bool { return unicode.IsLetter(r) || marks && unicode.IsMark(r) }
	punct := func(r rune) bool { return !unicode.IsSpace(r) && !letter(r) && !unicode.IsNumber(r) }
	if s[0] == '\'' {
		for _, end := range []string{"s", "t", "re", "ve", "m", "ll", "d"} {
			n := len(end) + 1
			if len(s) >= n && strings.EqualFold(s[1:n], end) {
				return n
			}
		}
	}
	r, n := utf8.DecodeRuneInString(s)
	if unicode.IsNumber(r) {
		return n
	}
	next, _ := utf8.DecodeRuneInString(s[n:])
	if letter(r) || (!newline(r) && n < len(s) && letter(next)) {
		for n < len(s) {
			ch, k := utf8.DecodeRuneInString(s[n:])
			if !letter(ch) {
				break
			}
			n += k
		}
		return n
	}
	if punct(r) || (r == ' ' && n < len(s) && punct(next)) {
		for n < len(s) {
			ch, k := utf8.DecodeRuneInString(s[n:])
			if !punct(ch) {
				break
			}
			n += k
		}
		for n < len(s) && newline(rune(s[n])) {
			n++
		}
		return n
	}
	lastLine, prev := 0, 0
	for i, ch := range s {
		if !unicode.IsSpace(ch) {
			if lastLine > 0 {
				return lastLine
			}
			return max(prev, n)
		}
		if newline(ch) {
			lastLine = i + 1
		}
		prev = i
	}
	if lastLine > 0 {
		return lastLine
	}
	return len(s)
}

// The heap selects the earliest applicable merge by rank, breaking ties
// left to right. Stale entries cost no rescans of a long word or URL.
type candidate struct {
	merge
	at  int
	key pair
}
type queue []candidate

func (q queue) Len() int { return len(q) }
func (q queue) Less(i, j int) bool {
	return q[i].rank < q[j].rank || q[i].rank == q[j].rank && q[i].at < q[j].at
}
func (q queue) Swap(i, j int) { q[i], q[j] = q[j], q[i] }
func (q *queue) Push(x any)   { *q = append(*q, x.(candidate)) }
func (q *queue) Pop() any     { n := len(*q) - 1; x := (*q)[n]; *q = (*q)[:n]; return x }

func (b *BPE) appendPiece(ids []int, s string) []int {
	if len(s) == 1 {
		return append(ids, b.bytes[s[0]])
	}
	if b.whole != nil {
		if id, ok := b.whole[s]; ok {
			return append(ids, id)
		}
	}
	list := make([]node, len(s))
	for i := range list {
		list[i] = node{b.bytes[s[i]], i - 1, i + 1}
	}
	return b.merge(ids, list)
}

type node struct{ id, prev, next int }

func (b *BPE) merge(ids []int, list []node) []int {
	var q queue
	offer := func(i int) {
		if i < 0 || list[i].next == len(list) {
			return
		}
		key := pair{list[i].id, list[list[i].next].id}
		if m, ok := b.rules[key]; ok {
			heap.Push(&q, candidate{m, i, key})
		}
	}
	for i := range list {
		offer(i)
	}
	for len(q) > 0 {
		c := heap.Pop(&q).(candidate)
		a := &list[c.at]
		if a.id != c.key.a || a.next == len(list) || list[a.next].id != c.key.b {
			continue
		}
		right := &list[a.next]
		right.id = -1
		a.id, a.next = c.id, right.next
		if a.next < len(list) {
			list[a.next].prev = c.at
		}
		offer(a.prev)
		offer(c.at)
	}
	for i := 0; i < len(list); i = list[i].next {
		ids = append(ids, list[i].id)
	}
	return ids
}

// EncodeAdded splits added tokens before applying the ordinary pre-tokenizer.
// Whitespace on either side of a tag remains part of the surrounding text.
func (b *BPE) EncodeAdded(s string) []int {
	var ids []int
	var longest [256]int
	for token := range b.Added {
		longest[token[0]] = max(longest[token[0]], len(token))
	}
	start := 0
	for i := 0; i < len(s); i++ {
		match := ""
		for n := min(len(s)-i, longest[s[i]]); n > 0; n-- {
			if _, ok := b.Added[s[i:i+n]]; ok {
				match = s[i : i+n]
				break
			}
		}
		if match != "" {
			ids = append(ids, b.Encode(s[start:i])...)
			ids = append(ids, b.Added[match])
			start = i + len(match)
			i = start - 1
		}
	}
	return append(ids, b.Encode(s[start:])...)
}

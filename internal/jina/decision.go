package jina

import (
	"bytes"
	"encoding/json"
	"fmt"
	"iter"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/adrianliechti/wingman-engine/internal/tokenizer"
)

const MarkerCount = choices + levels + 2

// DecisionRequest asks independent questions about one text or JSON state.
type DecisionRequest struct {
	State     any                         `json:"state"`
	Questions map[string]DecisionQuestion `json:"questions"`
}

// Criteria is an object of keyed choices, an ordered array of score
// levels, or optional definitions of "true" and "false" for noul.
type DecisionQuestion struct {
	Type         string `json:"type"`
	Instructions any    `json:"instructions,omitempty"`
	Criteria     any    `json:"criteria,omitempty"`
}

// Keep the input key order. The order determines which trained marker
// represents each option and can affect the probabilities.
func (r *DecisionRequest) UnmarshalJSON(data []byte) error {
	var wire struct {
		State     json.RawMessage             `json:"state"`
		Questions map[string]DecisionQuestion `json:"questions"`
		Assets    json.RawMessage             `json:"assets"`
	}
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	if wire.State == nil {
		return fmt.Errorf("decision request needs state")
	}
	if len(wire.Assets) > 0 {
		var assets []any
		if err := json.Unmarshal(wire.Assets, &assets); err != nil || len(assets) > 0 {
			return fmt.Errorf("Jina Decision accepts text or JSON state without assets")
		}
	}
	r.State, r.Questions = wire.State, wire.Questions
	return nil
}

func (q *DecisionQuestion) UnmarshalJSON(data []byte) error {
	var wire struct {
		Type         string          `json:"type"`
		Instructions json.RawMessage `json:"instructions"`
		Criteria     json.RawMessage `json:"criteria"`
	}
	d := json.NewDecoder(bytes.NewReader(data))
	d.DisallowUnknownFields()
	if err := d.Decode(&wire); err != nil {
		return err
	}
	q.Type, q.Instructions, q.Criteria = wire.Type, wire.Instructions, wire.Criteria
	return nil
}

type DecisionAnswer struct {
	Type          string                     `json:"type"`
	Noul          *float64                   `json:"noul,omitempty"`
	Choice        string                     `json:"choice,omitempty"`
	Score         *float64                   `json:"score,omitempty"`
	Confidence    *float64                   `json:"confidence,omitempty"`
	Probabilities map[string]float64         `json:"probabilities,omitempty"`
	Legend        map[string]json.RawMessage `json:"legend,omitempty"`
}

type DecisionResult struct {
	Answers     map[string]DecisionAnswer `json:"answers"`
	InputTokens int                       `json:"input_tokens"`
}

type Temperatures map[string]float64

func LoadTemperatures(dir string) (Temperatures, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "decision_config.json"))
	if err != nil {
		return nil, err
	}
	var cfg struct {
		Temperatures Temperatures `json:"temperatures"`
	}
	if err = json.Unmarshal(raw, &cfg); err != nil {
		return nil, err
	}
	t := cfg.Temperatures
	if len(t) != 3 || t["choice"] <= 0 || t["score"] <= 0 || t["noul"] <= 0 {
		return nil, fmt.Errorf("expected positive temperatures for choice, score and noul")
	}
	return t, nil
}

func CheckMarkers(tok *tokenizer.BPE, vocab int) error {
	for _, s := range []string{"<bos>", "<|turn>", "<turn|>", "<|channel>", "<channel|>"} {
		if _, ok := tok.Added[s]; !ok {
			return fmt.Errorf("missing decision token %s", s)
		}
	}
	for i := range MarkerCount {
		if tok.Added[marker(i)] != vocab+i {
			return fmt.Errorf("invalid decision marker %s", marker(i))
		}
	}
	return nil
}

type Question struct {
	Name         string
	IDs          []int
	kind         string
	offset       int
	options      []string
	descriptions []json.RawMessage
}

func compact(v any) (json.RawMessage, error) {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	raw := bytes.TrimSpace(b.Bytes())
	// RawMessage preserves the sender's escapes. The model was trained on
	// JSON with literal Unicode, so re-encode escaped strings without
	// decoding objects into maps (which would reorder the choice keys).
	if !bytes.Contains(raw, []byte(`\u`)) && !bytes.Contains(raw, []byte(`\/`)) {
		return raw, nil
	}
	d := json.NewDecoder(bytes.NewReader(raw))
	d.UseNumber()
	var out bytes.Buffer
	enc = json.NewEncoder(&out)
	enc.SetEscapeHTML(false)
	for d.InputOffset() < int64(len(raw)) {
		start := d.InputOffset()
		token, err := d.Token()
		if err != nil {
			return nil, err
		}
		part := raw[start:d.InputOffset()]
		s, ok := token.(string)
		if !ok || !bytes.ContainsRune(part, '\\') {
			out.Write(part)
			continue
		}
		out.Write(part[:bytes.IndexByte(part, '"')])
		if err := enc.Encode(s); err != nil {
			return nil, err
		}
		out.Truncate(out.Len() - 1) // remove Encoder's newline
	}
	return out.Bytes(), nil
}

var escapeMarker = func() *strings.Replacer {
	var pairs []string
	for i := range MarkerCount {
		s := marker(i)
		pairs = append(pairs, s, "<\\"+s[1:])
	}
	return strings.NewReplacer(pairs...)
}()
var escapeKey = strings.NewReplacer("&", "&amp;", "<", "&lt;", ">", "&gt;", "\"", "&quot;")

func decisionText(raw json.RawMessage) string {
	s := string(raw)
	if raw[0] == '"' {
		json.Unmarshal(raw, &s)
	}
	return escapeMarker.Replace(s)
}

func (q *Question) optionsFrom(criteria json.RawMessage) error {
	switch q.kind {
	case "score":
		q.offset = choices
		if err := json.Unmarshal(criteria, &q.descriptions); err != nil || len(q.descriptions) < 2 || len(q.descriptions) > levels {
			return fmt.Errorf("score needs an array of 2 to %d levels", levels)
		}
		for i := range q.descriptions {
			q.options = append(q.options, strconv.Itoa(i))
		}
	case "noul":
		q.offset = choices + levels
		var values map[string]json.RawMessage
		if err := json.Unmarshal(criteria, &values); err != nil {
			return fmt.Errorf("noul criteria must be an object")
		}
		for key := range values {
			if key != "true" && key != "false" {
				return fmt.Errorf("invalid noul key %q", key)
			}
		}
		q.options = []string{"true", "false"}
		q.descriptions = []json.RawMessage{values["true"], values["false"]}
	case "choice":
		d := json.NewDecoder(bytes.NewReader(criteria))
		if t, err := d.Token(); err != nil || t != json.Delim('{') {
			return fmt.Errorf("choice needs an object of options")
		}
		for d.More() {
			k, err := d.Token()
			if err != nil {
				return err
			}
			label := k.(string)
			if label == "" || slices.Contains(q.options, label) {
				return fmt.Errorf("invalid or duplicate choice key %q", label)
			}
			var desc json.RawMessage
			if err := d.Decode(&desc); err != nil {
				return err
			}
			q.options = append(q.options, label)
			q.descriptions = append(q.descriptions, desc)
			if len(q.options) > choices {
				return fmt.Errorf("choice accepts up to %d options", choices)
			}
		}
		if len(q.options) == 0 {
			return fmt.Errorf("choice needs at least one option")
		}
	default:
		return fmt.Errorf("expected choice, score or noul")
	}
	return nil
}

func (q *Question) prompt(state string, in DecisionQuestion) (string, error) {
	instructions, err := compact(in.Instructions)
	if err != nil {
		return "", err
	}
	if string(instructions) != "null" && !strings.ContainsRune("\"[{", rune(instructions[0])) {
		return "", fmt.Errorf("instructions must be a string, object, array or null")
	}
	criteria, err := compact(in.Criteria)
	if err != nil {
		return "", err
	}
	if err := q.optionsFrom(criteria); err != nil {
		return "", err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "<bos><|turn>system\n%s<turn|>\n<|turn>user\n<state>\n%s\n</state>\n<question>\n%s\n</question>\n", decisionSystem, state, decisionText(instructions))
	for i, key := range q.options {
		tag := marker(q.offset + i)
		desc := q.descriptions[i]
		if len(desc) == 0 || string(desc) == "null" {
			if q.kind == "noul" {
				fmt.Fprintln(&b, tag)
				continue
			}
			if q.kind == "score" {
				return "", fmt.Errorf("missing level %d description", i)
			}
		} else if !strings.ContainsRune("\"[{", rune(desc[0])) {
			return "", fmt.Errorf("invalid description for %q", key)
		}
		text := decisionText(desc)
		switch q.kind {
		case "choice":
			fmt.Fprintf(&b, "<choice key=\"%s\">\n%s\n%s\n</choice>\n", escapeKey.Replace(escapeMarker.Replace(key)), tag, text)
		case "score":
			fmt.Fprintf(&b, "<level index=\"%d\">\n%s\n%s\n</level>\n", i, tag, text)
		case "noul":
			label := []string{"yes", "no"}[i]
			fmt.Fprintf(&b, "<%s>\n%s\n%s\n</%s>\n", label, tag, text, label)
		}
	}
	b.WriteString("The marker:<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")
	return b.String(), nil
}

// Prepare yields one question at a time so that a long shared state
// occupies only one token buffer, independent of the number of questions.
func Prepare(tok *tokenizer.BPE, req DecisionRequest, limit int) iter.Seq2[Question, error] {
	return func(yield func(Question, error) bool) {
		if len(req.Questions) == 0 || req.State == nil {
			yield(Question{}, fmt.Errorf("provide state and at least one question"))
			return
		}
		raw, err := compact(req.State)
		if err != nil {
			yield(Question{}, err)
			return
		}
		state := decisionText(raw)
		for _, name := range slices.Sorted(maps.Keys(req.Questions)) {
			in := req.Questions[name]
			q := Question{Name: name, kind: in.Type}
			s, err := q.prompt(state, in)
			if err != nil {
				yield(Question{}, fmt.Errorf("question %q: %w", name, err))
				return
			}
			q.IDs = formatted(tok, s)
			if len(q.IDs) > limit {
				yield(Question{}, fmt.Errorf("question %q has %d tokens, context limit is %d", name, len(q.IDs), limit))
				return
			}
			if !yield(q, nil) {
				return
			}
		}
	}
}

// The marker head is linear. Apply temperature once to the requested
// options, without the language model's vocabulary soft cap.
func (q Question) Answer(logits []float32, t Temperatures) (DecisionAnswer, error) {
	a := DecisionAnswer{Type: q.kind}
	if len(logits) != MarkerCount {
		return a, fmt.Errorf("expected %d decision logits", MarkerCount)
	}
	z := logits[q.offset:][:len(q.options)]
	best := 0
	for i, v := range z {
		if v > z[best] {
			best = i
		}
	}
	var sum float64
	p := make([]float64, len(z))
	for i, v := range z {
		p[i] = math.Exp((float64(v) - float64(z[best])) / t[q.kind])
		sum += p[i]
	}
	if math.IsNaN(sum) || math.IsInf(sum, 0) {
		return a, fmt.Errorf("non-finite decision logits")
	}
	for i := range p {
		p[i] /= sum
	}
	if q.kind == "noul" {
		a.Noul = &p[0]
		return a, nil
	}
	a.Probabilities = make(map[string]float64)
	for i, key := range q.options {
		a.Probabilities[key] = p[i]
	}
	confidence := 1.0
	a.Confidence = &confidence
	n := float64(len(p))
	if q.kind == "choice" {
		a.Choice = q.options[best]
		if n > 1 {
			confidence = max(0, (p[best]-1/n)/(1-1/n))
		}
	} else {
		var score, distance, uniform float64
		a.Legend = make(map[string]json.RawMessage)
		for i, key := range q.options {
			score += float64(i) * p[i]
			distance += math.Abs(float64(i-best)) * p[i]
			uniform += math.Abs(float64(i)-(n-1)/2) / n
			a.Legend[key] = q.descriptions[i]
		}
		a.Score = &score
		confidence = max(0, 1-distance/uniform)
	}
	return a, nil
}

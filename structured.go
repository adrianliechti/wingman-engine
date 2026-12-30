package engine

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/adrianliechti/wingman-engine/internal/grammar"
)

// A constrained reply is buffered until the entire value is accepted. This
// also keeps model-specific control markers inside JSON strings literal.
type structured struct {
	*grammar.Decoder
	text                 strings.Builder
	tools, plainResponse bool
	tokens               []grammarToken
	first                [256]int8
	plain, canEnd        bool
}

type grammarToken struct {
	piece      string
	plain, end bool
}

func (e *Engine) grammarTokens() []grammarToken {
	e.languageOnce.Do(func() {
		e.language = make([]grammarToken, e.cfg.Vocab)
		for id := range e.language {
			p := e.tok.Piece(id)
			if e.isEnd(id, p) {
				e.language[id].end = true
				continue
			}
			if _, special := e.tok.SpecialToken(p); special || p == "" {
				continue
			}
			plain := utf8.ValidString(p)
			for i := 0; i < len(p) && plain; i++ {
				plain = p[i] >= 0x20 && p[i] != '"' && p[i] != '\\'
			}
			e.language[id] = grammarToken{piece: p, plain: plain}
		}
	})
	return e.language
}

func (e *Engine) constrain(r *Request) (*structured, error) {
	if r.JSONSchema == nil && !r.RequireTool && !r.StrictTools {
		return nil, nil
	}
	if len(r.Stop) > 0 {
		return nil, errors.New("stop sequences can truncate a structured reply")
	}
	var rule *grammar.Rule
	var err error
	var instruction string
	if r.JSONSchema != nil {
		rule, err = grammar.Compile(r.JSONSchema)
		if err != nil {
			return nil, fmt.Errorf("response schema: %w", err)
		}
		schema, _ := json.Marshal(r.JSONSchema)
		instruction = "Return only JSON matching this schema.\n" + string(schema)
	}
	c := &structured{tools: len(r.Tools) > 0, plainResponse: r.JSONSchema == nil}
	if r.RequireTool || r.StrictTools || c.tools {
		if r.Prompt != "" || len(r.Tools) == 0 {
			return nil, errors.New("constrained function calls require chat messages and tools")
		}
		tools := make(map[string]map[string]any, len(r.Tools))
		for _, tool := range r.Tools {
			if _, seen := tools[tool.Name]; seen || strings.TrimSpace(tool.Name) == "" || !utf8.ValidString(tool.Name) {
				return nil, errors.New("expected distinct, nonempty function names")
			}
			tools[tool.Name] = tool.Parameters
		}
		defs, err := json.Marshal(r.Tools)
		if err != nil {
			return nil, err
		}
		instruction = "Available functions\n" + string(defs) + "\nReturn one JSON function call with the name first, then arguments.\n" + `{"name":"function_name","arguments":{}}`
		if r.RequireTool {
			rule = nil
		} else if rule == nil {
			rule, _ = grammar.Compile(map[string]any{"type": "string"})
			instruction += "\nTo answer directly instead, return " + `{"response":"your answer"}`
		} else {
			schema, _ := json.Marshal(r.JSONSchema)
			instruction += "\nTo answer directly instead, return a JSON object with only the key response. Its value must match this schema.\n" + string(schema)
		}
		rule, err = grammar.Calls(tools, rule)
		if err != nil {
			return nil, err
		}
		// The envelope replaces the model's native tool declaration syntax.
		r.Tools = nil
	}
	if len(r.Messages) > 0 {
		if r.Messages[0].Role == "system" {
			r.Messages = slices.Clone(r.Messages)
			r.Messages[0].Text += "\n\n" + instruction
		} else {
			r.Messages = append([]Message{{Role: "system", Text: instruction}}, r.Messages...)
			if r.Cache.ThroughMessage > 0 {
				r.Cache.ThroughMessage++
			}
		}
	}
	c.Decoder = grammar.New(rule)
	c.tokens = e.grammarTokens()
	c.reset()
	return c, nil
}

func (c *structured) reset() {
	clear(c.first[:])
	c.canEnd, c.plain = c.Complete(), c.PlainString()
}

func (c *structured) allowed(id int) bool {
	t := c.tokens[id]
	if t.end {
		return c.canEnd
	}
	if t.piece == "" {
		return false
	}
	if c.plain && t.plain {
		return true
	}
	first := t.piece[0]
	if c.first[first] == 0 {
		c.first[first] = -1
		if c.Allows(t.piece[:1]) {
			c.first[first] = 1
		}
	}
	return c.first[first] > 0 && (len(t.piece) == 1 || c.Allows(t.piece))
}

func (c *structured) greedy(logits []float32) int {
	best := -1
	peak := float32(math.Inf(-1))
	for id, v := range logits {
		if v != v || math.IsInf(float64(v), 1) {
			return -1
		}
		if v > peak && c.allowed(id) {
			best, peak = id, v
		}
	}
	return best
}

func (c *structured) push(id int, last bool) (Chunk, bool, error) {
	t := c.tokens[id]
	if !t.end {
		if !c.Push(t.piece) {
			return Chunk{}, false, errors.New("token violates JSON grammar")
		}
		c.text.WriteString(t.piece)
		c.reset()
	}
	if !c.Done() && !(c.canEnd && (last || t.end)) {
		return Chunk{}, false, nil
	}
	data := c.text.String()
	if !json.Valid([]byte(data)) {
		return Chunk{}, false, errors.New("invalid structured output")
	}
	if !c.tools {
		return Chunk{Text: data}, true, nil
	}
	var envelope struct {
		ToolCall
		Response json.RawMessage `json:"response"`
	}
	if err := json.Unmarshal([]byte(data), &envelope); err != nil {
		return Chunk{}, false, err
	}
	if envelope.Response != nil {
		text := string(envelope.Response)
		if c.plainResponse {
			if err := json.Unmarshal(envelope.Response, &text); err != nil {
				return Chunk{}, false, err
			}
		}
		return Chunk{Text: text}, true, nil
	}
	if !envelope.ToolCall.Valid() {
		return Chunk{}, false, errors.New("invalid structured function call")
	}
	return Chunk{ToolCall: &envelope.ToolCall}, true, nil
}

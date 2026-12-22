package engine

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"slices"
	"testing"
)

type jsonPredictor struct {
	*scriptedPredictor
	tokens []int
	at     int
}

func (p *jsonPredictor) Forward(_ context.Context, ids []int, pos int) ([]float32, error) {
	p.committed = append(p.committed[:pos], ids...)
	out := make([]float32, p.vocab)
	for i := range out {
		out[i] = -1000
	}
	// Invalid native delimiters and premature EOS would win before masking.
	out[258], out[257] = 250, 200
	if p.at < len(p.tokens) {
		out[p.tokens[p.at]] = 100
	}
	p.at++
	return out, nil
}

func TestConstrainedSampling(t *testing.T) {
	const expected = `{"city":"hello","days":3}`
	schema := map[string]any{"type": "object", "properties": map[string]any{"city": map[string]any{"type": "string"}, "days": map[string]any{"type": "integer", "minimum": 1, "maximum": 7}}, "required": []string{"city", "days"}, "additionalProperties": false}
	for _, r := range []Request{{}, {Temperature: .7, TopK: 1}, {Temperature: .5, TopP: .9, MinP: .1, PresencePenalty: .3}, {Temperature: .9, MinP: .1}, {ModelSampling: true}} {
		e, p := scripted(t, 3)
		tokens := e.tok.Encode(expected)
		if !slices.Contains(tokens, 266) {
			t.Fatal("test needs multi-byte hello token")
		}
		test := &jsonPredictor{scriptedPredictor: p, tokens: tokens}
		e.run = test
		r.JSONSchema, r.Prompt, r.MaxTokens = schema, "test", len(tokens)
		text, c, err := collect(e, r)
		if err != nil || text != expected || c.Finish != EndTurn || c.OutputTokens != len(tokens) || c.Speculation.Verifications != 0 {
			t.Fatalf("response %q %+v err=%v", text, c, err)
		}
		// The first token is restored from the prompt checkpoint. Ending
		// one token early cannot publish an unterminated document.
		test.at = 1
		r.MaxTokens--
		text, c, err = collect(e, r)
		if err != nil || text != "" || c.Finish != MaxTokens || c.CachedTokens != c.InputTokens {
			t.Fatal(text, c, err)
		}
	}
}

func TestConstrainedTool(t *testing.T) {
	for _, tc := range []struct {
		payload, answer string
		require         bool
	}{
		{`{"name":"weather","arguments":{"days":7}}`, "", true},
		{`{"response":"literal <tool_call> marker"}`, "literal <tool_call> marker", false},
	} {
		e, p := scripted(t, 2)
		ids := e.tok.Encode(tc.payload)
		e.run = &jsonPredictor{scriptedPredictor: p, tokens: ids}
		r := Request{Tools: []Tool{{Name: "weather", Parameters: map[string]any{"type": "object", "properties": map[string]any{"days": map[string]any{"type": "integer", "minimum": 1, "maximum": 7}}, "required": []string{"days"}}}}, StrictTools: true, RequireTool: tc.require, Thinking: true, MaxTokens: len(ids), Messages: []Message{{Role: "system", Text: "original"}, {Role: "user", Text: "question"}}}
		var reply Chunk
		for c, err := range e.Generate(context.Background(), r) {
			if err != nil {
				t.Fatal(err)
			}
			if c.Finish == "" {
				reply = c
			} else if c.Finish != EndTurn {
				t.Fatal(c)
			}
		}
		if tc.require {
			if reply.ToolCall == nil || reply.ToolCall.Name != "weather" || string(reply.ToolCall.Arguments) != `{"days":7}` || reply.Text != "" {
				t.Fatal(reply)
			}
		} else if reply.ToolCall != nil || reply.Text != tc.answer {
			t.Fatal(reply)
		}
		if r.Messages[0].Text != "original" {
			t.Fatal("mutated caller messages")
		}
	}
}

func TestConstraintFailures(t *testing.T) {
	e := fixture(t, Options{})
	for _, r := range []Request{
		{Prompt: "bad", JSONSchema: map[string]any{"pattern": "abc"}},
		{Prompt: "bad", Stop: []string{"}"}, JSONSchema: map[string]any{}},
		{Messages: []Message{{Role: "user", Text: "bad"}}, RequireTool: true},
		{Messages: []Message{{Role: "user", Text: "bad"}}, RequireTool: true, Tools: []Tool{{Name: "test"}, {Name: "test"}}},
		{Messages: []Message{{Role: "user", Text: "bad"}}, StrictTools: true, Tools: []Tool{{Name: "test", Parameters: map[string]any{"type": "number"}}}},
	} {
		if _, _, err := collect(e, r); !errors.Is(err, ErrInvalidRequest) {
			t.Fatal(err)
		}
	}
	if text, _, err := collect(e, Request{Messages: []Message{{Role: "user", Text: "hello"}}}); err != nil || text != "OK" {
		t.Fatal(text, err)
	}
}

func TestConstrainedSoftcap(t *testing.T) {
	e, err := Open(museFixture(t), Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	for _, r := range []Request{{}, {Temperature: 1}, {Temperature: 1, TopK: 1}, {ModelSampling: true}} {
		r.Prompt = "test"
		r.JSONSchema = map[string]any{"const": "ok"}
		c, err := e.constrain(&r)
		if err != nil {
			t.Fatal(err)
		}
		draw := e.newSampler(r, c)
		for step, id := range e.tok.Encode(`"ok"`) {
			logits := make([]float32, e.cfg.Vocab)
			for i := range logits {
				logits[i] = float32(math.Inf(-1))
			}
			logits[e.cfg.EOS] = 100
			logits[id] = 1
			picked := draw(logits)
			if picked != id {
				t.Fatalf("step %d picked %d, want %d", step, picked, id)
			}
			if _, _, err := c.push(picked, false); err != nil {
				t.Fatal(err)
			}
		}
		if !c.Done() || !json.Valid([]byte(c.text.String())) {
			t.Fatal(c.text.String())
		}
	}
}

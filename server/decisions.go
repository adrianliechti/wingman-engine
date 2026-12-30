package main

import (
	"bytes"
	"context"
	"encoding/json"
	"encoding/json/jsontext"
	jsonv2 "encoding/json/v2"
	"errors"
	"fmt"
	"strconv"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman/pkg/provider"
	"github.com/adrianliechti/wingman/server/openai/decisions"
)

// The Jina API identifies questions by key. Wingman's OpenAI endpoint
// identifies them by array position and accepts caller-defined level values.
func (a encoderAPI) decide(ctx context.Context, body []byte) (any, error) {
	var fields struct {
		Input jsontext.Value `json:"input"`
		State jsontext.Value `json:"state"`
	}
	if err := jsonv2.Unmarshal(body, &fields); err != nil {
		return nil, err
	}
	if len(fields.Input) != 0 {
		if len(fields.State) != 0 {
			return nil, errors.New("specify either input or state")
		}
		return a.openAIDecision(ctx, body)
	}
	var req engine.DecisionRequest
	if err := json.Unmarshal(body, &req); err != nil {
		return nil, err
	}
	out, err := a.model.Decide(ctx, req)
	if err != nil {
		return nil, modelError(err)
	}
	answers := make(map[string]any, len(out.Answers))
	for name, answer := range out.Answers {
		switch answer.Type {
		case "noul":
			answers[name] = map[string]any{"noul": answer.Noul}
		case "choice":
			answers[name] = map[string]any{"choice": answer.Choice, "probabilities": answer.Probabilities, "confidence": answer.Confidence}
		case "score":
			probs := make([]float64, len(answer.Probabilities))
			legend := make([]json.RawMessage, len(probs))
			for i := range probs {
				key := strconv.Itoa(i)
				probs[i], legend[i] = answer.Probabilities[key], answer.Legend[key]
			}
			answers[name] = map[string]any{"score": answer.Score, "probabilities": probs, "legend": legend, "confidence": answer.Confidence}
		}
	}
	return map[string]any{"model": a.name, "answers": answers, "usage": map[string]int{"total_tokens": out.InputTokens}}, nil
}

func textOnly(parts []provider.Content) bool {
	for _, c := range parts {
		if c.File != nil {
			return false
		}
		if c.ToolResult != nil {
			for _, p := range c.ToolResult.Parts {
				if p.File != nil {
					return false
				}
			}
		}
	}
	return true
}

func described(label, description string) string {
	if label == "" {
		return description
	}
	if description == "" {
		return label
	}
	return label + ": " + description
}

func (a encoderAPI) openAIDecision(ctx context.Context, body []byte) (any, error) {
	var req decisions.Request
	if err := jsonv2.Unmarshal(body, &req); err != nil {
		return nil, err
	}
	input, err := req.ProviderInput()
	if err != nil {
		return nil, err
	}
	for _, m := range input.Messages {
		if !textOnly(m.Content) {
			return nil, errors.New("Jina Decision does not accept images")
		}
	}
	in := engine.DecisionRequest{State: json.RawMessage(req.Input), Questions: make(map[string]engine.DecisionQuestion)}
	for i, src := range input.Questions {
		if parts, ok := src.Instructions.([]provider.Content); ok && !textOnly(parts) {
			return nil, errors.New("Jina Decision does not accept images")
		}
		wire := req.Questions[i]
		q := engine.DecisionQuestion{Instructions: json.RawMessage(wire.Instructions)}
		switch {
		case src.Noul != nil:
			q.Type = "noul"
		case src.Choice != nil:
			// A map would sort positions 10 and above ahead of position 2.
			var buf bytes.Buffer
			buf.WriteByte('{')
			for j, c := range wire.Choices {
				if j > 0 {
					buf.WriteByte(',')
				}
				desc, err := json.Marshal(described(fmt.Sprint(c.Value), c.Description))
				if err != nil {
					return nil, err
				}
				fmt.Fprintf(&buf, "%q:%s", src.Choice.Options[j].Label, desc)
			}
			buf.WriteByte('}')
			q.Type, q.Criteria = "choice", json.RawMessage(buf.Bytes())
		case src.Score != nil:
			levels := make([]string, len(wire.Levels))
			for j, level := range wire.Levels {
				levels[j] = described(level.Label, level.Description)
				if levels[j] == "" && level.Value != nil {
					levels[j] = strconv.Itoa(*level.Value)
				}
			}
			q.Type, q.Criteria = "score", levels
		}
		in.Questions[src.ID] = q
	}
	out, err := a.model.Decide(ctx, in)
	if err != nil {
		return nil, modelError(err)
	}
	result := &provider.Decision{Model: a.name, Usage: &provider.Usage{InputTokens: out.InputTokens}}
	for _, q := range input.Questions {
		x, ok := out.Answers[q.ID]
		if !ok {
			return nil, modelError(errors.New("incomplete decision response"))
		}
		answer := provider.DecisionAnswer{ID: q.ID}
		switch x.Type {
		case "noul":
			answer.Noul = &provider.NoulAnswer{Probability: *x.Noul}
		case "choice":
			answer.Choice = &provider.ChoiceAnswer{Choice: x.Choice, Confidence: *x.Confidence, Probabilities: x.Probabilities}
		case "score":
			score := &provider.ScoreAnswer{Confidence: *x.Confidence}
			for i := range q.Score.Levels {
				p := x.Probabilities[strconv.Itoa(i)]
				value := i
				if len(q.Score.Values) > i {
					value = q.Score.Values[i]
				}
				score.Score += float64(value) * p
				score.Levels = append(score.Levels, provider.ScoreLevel{Value: value, Probability: p})
			}
			answer.Score = score
		}
		result.Answers = append(result.Answers, answer)
	}
	return decisions.FromDecision(req, input, result)
}

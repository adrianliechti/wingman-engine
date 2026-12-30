package model

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
)

// Decider scores named questions about a shared state.
type Decider interface {
	Model
	Decide(context.Context, DecisionRequest) (DecisionResult, error)
}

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
			return fmt.Errorf("decision requests accept text or JSON state without assets")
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

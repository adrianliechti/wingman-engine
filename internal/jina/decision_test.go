package jina

import (
	"encoding/json"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/pkg/model"
)

func TestDecisionPrompt(t *testing.T) {
	var req model.DecisionRequest
	if err := json.Unmarshal([]byte(`{
		"state":{"z":"<|choice_1|>","a":2},
		"questions":{"q":{"type":"choice","instructions":["literal <|no|>"],
		"criteria":{"z&<\"":"literal <|choice_0|>","a":null}}}
	}`), &req); err != nil {
		t.Fatal(err)
	}
	in := req.Questions["q"]
	raw, err := compact(req.State)
	if err != nil {
		t.Fatal(err)
	}
	q := Question{kind: in.Type}
	prompt, err := q.prompt(decisionText(raw), in)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(q.options, []string{`z&<"`, "a"}) {
		t.Fatal(q.options)
	}
	for _, part := range []string{
		`{"z":"<\|choice_1|>","a":2}`,
		`["literal <\|no|>"]`,
		`<choice key="z&amp;&lt;&quot;">`,
		"<|choice_1|>\nnull\n</choice>",
		"The marker:<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
	} {
		if !strings.Contains(prompt, part) {
			t.Errorf("missing %q", part)
		}
	}
	if strings.Count(prompt, marker(0)) != 1 || strings.Count(prompt, marker(1)) != 1 || strings.Contains(prompt, "<|no|>") {
		t.Fatal("unexpected marker in caller content")
	}
}

func TestDecisionEscapes(t *testing.T) {
	const input = `{"z":"caf\u00e9","a":["\u003c|yes|\u003e","\ud83d\udccd","a\/b","\\u003c","\n\""],"\u00e4":12345678901234567890}`
	raw, err := compact(json.RawMessage(input))
	if err != nil {
		t.Fatal(err)
	}
	const want = `{"z":"café","a":["<\|yes|>","📍","a/b","\\u003c","\n\""],"ä":12345678901234567890}`
	if got := decisionText(raw); got != want {
		t.Fatalf("got %s, want %s", got, want)
	}
}

func TestAnswer(t *testing.T) {
	temps := Temperatures{"choice": 2, "noul": .5, "score": 1}
	logits := make([]float32, MarkerCount)
	// Very large common offsets must cancel before exponentiation.
	logits[0], logits[1] = 1000, 1002
	logits[choices], logits[choices+1], logits[choices+2] = 0, 0, float32(math.Log(2))
	logits[choices+levels] = .5
	want := 1 / (1 + math.Exp(-1))
	for _, in := range []model.DecisionQuestion{
		{Type: "choice", Criteria: map[string]string{"a": "first", "b": "second"}},
		{Type: "noul"},
		{Type: "score", Criteria: []string{"bad", "ok", "good"}},
	} {
		q := Question{kind: in.Type}
		if _, err := q.prompt("state", in); err != nil {
			t.Fatal(err)
		}
		a, err := q.Answer(logits, temps)
		if err != nil {
			t.Fatal(err)
		}
		switch a.Type {
		case "choice":
			if a.Choice != "b" || math.Abs(a.Probabilities["b"]-want) > 1e-7 || math.Abs(*a.Confidence-(2*want-1)) > 1e-7 {
				t.Fatal(a)
			}
		case "noul":
			if math.Abs(*a.Noul-want) > 1e-7 || a.Confidence != nil {
				t.Fatal(a)
			}
		case "score":
			if math.Abs(*a.Score-1.25) > 1e-7 || string(a.Legend["1"]) != `"ok"` || *a.Confidence != 0 {
				t.Fatal(a)
			}
		}
	}
}

func TestInvalidDecision(t *testing.T) {
	for _, input := range []model.DecisionQuestion{
		{Type: "other"}, {Type: "noul", Instructions: 2}, {Type: "noul", Criteria: map[string]string{"no": "X"}},
		{Type: "choice", Criteria: map[string]string{}}, {Type: "choice", Criteria: json.RawMessage(`{"a":1}`)},
		{Type: "choice", Criteria: json.RawMessage(`{"a":"x","a":"y"}`)},
		{Type: "score", Criteria: []string{"x"}}, {Type: "score", Criteria: make([]string, 11)},
		{Type: "score", Criteria: []any{"x", nil}},
	} {
		q := Question{kind: input.Type}
		if _, err := q.prompt("state", input); err == nil {
			t.Errorf("accepted %+v", input)
		}
	}
}

func TestRerankerDelimiters(t *testing.T) {
	// Removing the inner delimiter exposes an outer one.
	nested := docMarker[:4] + queryMarker + docMarker[4:]
	if got := stripMarkers("a" + nested + "b" + docMarker + "c"); got != "abc" {
		t.Fatal(got)
	}
	p := rankingPrompt(queryMarker, []string{docMarker, nested}, queryMarker)
	if strings.Count(p, docMarker) != 2 || strings.Count(p, queryMarker) != 1 {
		t.Fatal("caller text inserted a ranking marker")
	}
}

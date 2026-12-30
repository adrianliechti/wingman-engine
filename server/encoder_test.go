package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

type encoderStub struct {
	task   string
	embed  engine.EmbedRequest
	rerank engine.RerankRequest
	decide engine.DecisionRequest
}

func (s *encoderStub) Task() string { return s.task }

func (s *encoderStub) Embed(_ context.Context, req engine.EmbedRequest) (engine.EmbedResult, error) {
	s.embed = req
	if len(req.Inputs) == 0 {
		return engine.EmbedResult{}, fmt.Errorf("%w: missing input", engine.ErrInvalidRequest)
	}
	if req.Task == "fail" {
		return engine.EmbedResult{}, fmt.Errorf("device failed")
	}
	var out engine.EmbedResult
	for range req.Inputs {
		out.Embeddings = append(out.Embeddings, []float32{1, -1})
		out.InputTokens += 3
	}
	return out, nil
}

func (s *encoderStub) Rerank(_ context.Context, req engine.RerankRequest) (engine.RerankResult, error) {
	s.rerank = req
	if len(req.Documents) != 2 {
		return engine.RerankResult{}, fmt.Errorf("%w: missing documents", engine.ErrInvalidRequest)
	}
	return engine.RerankResult{
		Results:     []engine.RankingResult{{Index: 1, Document: req.Documents[1], RelevanceScore: .75}},
		InputTokens: 7,
	}, nil
}

func (s *encoderStub) Decide(_ context.Context, req engine.DecisionRequest) (engine.DecisionResult, error) {
	s.decide = req
	p, score, confidence := .85, .75, .5
	out := engine.DecisionResult{Answers: make(map[string]engine.DecisionAnswer), InputTokens: 13}
	for k, q := range req.Questions {
		answer := engine.DecisionAnswer{Type: q.Type}
		switch q.Type {
		case "noul":
			answer.Noul = &p
		case "choice":
			answer.Choice = "1"
			answer.Confidence = &confidence
			answer.Probabilities = map[string]float64{"0": .25, "1": .75}
		case "score":
			answer.Score, answer.Confidence = &score, &confidence
			answer.Probabilities = map[string]float64{"0": .25, "1": .75}
			answer.Legend = map[string]json.RawMessage{"0": json.RawMessage(`"low"`), "1": json.RawMessage(`"high"`)}
		default:
			return engine.DecisionResult{}, fmt.Errorf("%w: unsupported question", engine.ErrInvalidRequest)
		}
		out.Answers[k] = answer
	}
	return out, nil
}

func TestJinaAPI(t *testing.T) {
	var pngData bytes.Buffer
	if err := png.Encode(&pngData, image.NewRGBA(image.Rect(0, 0, 4, 3))); err != nil {
		t.Fatal(err)
	}
	url := "data:image/png;base64," + base64.StdEncoding.EncodeToString(pngData.Bytes())
	s := &encoderStub{task: "embed"}
	request := func(path, body string, code int, contains ...string) {
		t.Helper()
		method := "POST"
		if body == "" {
			method = "GET"
		}
		w := httptest.NewRecorder()
		encoderHandler("test", s).ServeHTTP(w, httptest.NewRequest(method, "/v1/"+path, strings.NewReader(body)))
		if w.Code != code || !json.Valid(w.Body.Bytes()) {
			t.Fatalf("%s returned %d %s", path, w.Code, w.Body)
		}
		for _, sub := range contains {
			if !strings.Contains(w.Body.String(), sub) {
				t.Errorf("%s missing %s in %s", path, sub, w.Body)
			}
		}
	}
	request("models", "", 200, `"id":"test"`)
	request("embeddings", `{"model":"missing","input":"hey"}`, 404)
	request("embeddings", strings.Repeat(" ", (4<<20)+1), 413)
	request("embeddings", `{"input":"query","task":"fail"}`, 500, "model inference failed")
	request("embeddings", `{"input":"hi","encoding_format":"base64"}`, 200, `"embedding":"AACAPwAAgL8="`, `"total_tokens":3`)
	request("embeddings", fmt.Sprintf(`{"model":"test","input":["search",{"text":"color","image":%q,"audio":[1,2],"video":[%q],"fps":2}],"task":"retrieval","prompt_name":"query","dimensions":2}`, url, url), 200,
		`"embedding":[1,-1]`, `"index":1`, `"total_tokens":6`)
	if req := s.embed; req.Dimensions != 2 || req.Task != "retrieval" || req.PromptName != "query" || len(req.Inputs) != 2 || req.Inputs[0].Text != "search" ||
		req.Inputs[1].Text != "color" || req.Inputs[1].Image.Bounds().Dx() != 4 || len(req.Inputs[1].Video) != 1 || req.Inputs[1].FPS != 2 || len(req.Inputs[1].Audio) != 2 {
		t.Fatalf("embedding request: %+v", req)
	}
	request("embeddings", fmt.Sprintf(`{"input":[["caption",{"image":%q},{"text":"more"}]]}`, url), 200, `"total_tokens":3`)
	if req := s.embed; len(req.Inputs) != 1 || len(req.Inputs[0].Parts) != 3 || req.Inputs[0].Parts[0].Text != "caption" ||
		req.Inputs[0].Parts[1].Image.Bounds().Dx() != 4 || req.Inputs[0].Parts[2].Text != "more" {
		t.Fatalf("ordered embedding parts: %+v", req)
	}
	for _, body := range []string{`{}`, `{"input":5}`, `{"input":{"image":"http://example.org"}}`, `{"input":"hi","dimensions":0}`,
		`{"input":[]}`, `{"input":[[]]}`, `{"input":[[["nested"]]]}`, `{"input":"a"}{}`} {
		request("embeddings", body, 400)
	}
	s.task = "rerank"
	request("rerank", `{"query":"city","documents":["apple",{"text":"Bern"}],"top_n":1,"instruction":"pick city"}`, 200, `"index":1`, `"text":"Bern"`, `"relevance_score":0.75`, `"total_tokens":7`)
	if req := s.rerank; !slices.Equal(req.Documents, []string{"apple", "Bern"}) || req.TopN != 1 || req.Instruction != "pick city" {
		t.Fatal(req)
	}
	request("rerank", `{"query":"q","documents":[{"image":"url"}]}`, 400)
	request("rerank", `{"query":"q","documents":[]}`, 400)

	s.task = "decide"
	request("decisions", `{"state":{"z":1,"a":2},"questions":{"ok":{"type":"noul","instructions":"Is it ok?"},"severity":{"type":"score","criteria":["low","high"]}}}`, 200,
		`"ok":{"noul":0.85}`, `"legend":["low","high"]`, `"probabilities":[0.25,0.75]`)
	if state := string(s.decide.State.(json.RawMessage)); state != `{"z":1,"a":2}` {
		t.Fatal(state)
	}
	request("decisions", `{"model":"test","input":"example","questions":[{"type":"predicate","id":"a","instructions":"ok?"},{"type":"choice","instructions":"choose","choices":[{"value":"x"},{"value":false}]},{"type":"score","instructions":"rate","levels":[{"label":"bad","value":2},{"label":"good","value":6}]}]}`, 200,
		`"id":"a"`, `"probability":0.85`, `"choice":false`, `"score":5`, `"total_tokens":13`)
	if got := string(s.decide.Questions["1"].Criteria.(json.RawMessage)); got != `{"0":"x","1":"false"}` {
		t.Fatal(got)
	}
	request("decisions", `{"state":"a","input":"b"}`, 400)
	request("decisions", `{"input":"b","questions":[{"type":"unknown"}]}`, 400)
}

// Exercise the engine's own validation and JSON encoding with local weights.
func TestJinaCheckpoints(t *testing.T) {
	for _, tc := range []struct {
		path, body, field, invalid string
	}{
		{
			"embeddings", `{"input":["one","two"],"dimensions":8}`, "data",
			`{"input":"one","dimensions":65}`,
		},
		{
			"rerank", `{"query":"q","documents":["one","two"],"return_embeddings":true}`, "results",
			`{"query":"q","documents":["one"],"top_n":-1}`,
		},
		{
			"decisions", `{"state":"one","questions":{"ok":{"type":"noul","instructions":"OK?"},"level":{"type":"score","criteria":["low","high"]}}}`, "answers",
			`{"state":"one","questions":{"level":{"type":"score","criteria":[]}}}`,
		},
	} {
		t.Run(tc.path, func(t *testing.T) {
			dir := t.TempDir()
			var err error
			if tc.path == "decisions" {
				err = testmodel.Gemma(dir, true, true)
			} else {
				err = testmodel.Jina(dir, tc.path == "embeddings")
			}
			if err != nil {
				t.Fatal(err)
			}
			e, err := engine.Open(dir, engine.Options{CacheDir: "-"})
			if err != nil {
				t.Fatal(err)
			}
			defer e.Close()
			h := encoderHandler("test", e)
			post := func(body string, code int) map[string]any {
				t.Helper()
				w := httptest.NewRecorder()
				h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/"+tc.path, strings.NewReader(body)))
				var resp map[string]any
				if w.Code != code || json.Unmarshal(w.Body.Bytes(), &resp) != nil {
					t.Fatalf("got %d %s", w.Code, w.Body)
				}
				return resp
			}
			post(tc.invalid, 400)
			resp := post(tc.body, 200)
			usage, _ := resp["usage"].(map[string]any)
			total, _ := usage["total_tokens"].(float64)
			var count int
			switch results := resp[tc.field].(type) {
			case []any:
				count = len(results)
			case map[string]any:
				count = len(results)
			}
			if resp["model"] != "test" || total <= 0 || count != 2 {
				t.Fatal(resp)
			}
		})
	}
}

func TestClipstralAPI(t *testing.T) {
	dir := t.TempDir()
	if err := testmodel.Clipstral(dir); err != nil {
		t.Fatal(err)
	}
	e, err := engine.Open(dir, engine.Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	h := encoderHandler("clipstral", e)
	var pngData bytes.Buffer
	if err := png.Encode(&pngData, image.NewRGBA(image.Rect(0, 0, 4, 3))); err != nil {
		t.Fatal(err)
	}
	url := "data:image/png;base64," + base64.StdEncoding.EncodeToString(pngData.Bytes())
	body := fmt.Sprintf(`{"input":["station",{"image":%q},{"video":[%q,%q]}]}`, url, url, url)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/embeddings", strings.NewReader(body)))
	var out struct {
		Model string
		Data  []struct {
			Index     int
			Embedding []float32
		}
	}
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil || w.Code != 200 || out.Model != "clipstral" || len(out.Data) != 3 {
		t.Fatal(w.Code, w.Body, err)
	}
	for i, v := range out.Data {
		if v.Index != i || len(v.Embedding) != 64 {
			t.Fatalf("vector %d: %+v", i, v)
		}
	}
	for _, bad := range []string{`{"input":"text","task":"retrieval"}`, `{"input":[{"audio":[0,1]}]}`, `{"input":[["a","b"]]}`} {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/embeddings", strings.NewReader(bad)))
		if w.Code != 400 {
			t.Fatal(w.Code, w.Body)
		}
	}
}

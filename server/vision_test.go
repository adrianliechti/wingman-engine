package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/png"
	"net/http/httptest"
	"strings"
	"testing"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
	"github.com/adrianliechti/wingman-engine/server/local"
)

func TestVisionEndpoints(t *testing.T) {
	dir := t.TempDir()
	if err := testmodel.Vision(dir); err != nil {
		t.Fatal(err)
	}
	e, err := engine.Open(dir, engine.Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	handler := handler("vision", &local.Completer{Model: "vision", Engine: e})
	var data bytes.Buffer
	if err := png.Encode(&data, image.NewGray(image.Rect(0, 0, 32, 32))); err != nil {
		t.Fatal(err)
	}
	url := "data:image/png;base64," + base64.StdEncoding.EncodeToString(data.Bytes())
	for _, tc := range []struct {
		route, body string
		status      int
	}{
		{"chat/completions", `{"model":"vision","max_tokens":1,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"` + url + `"}},{"type":"text","text":"hello"}]}]}`, 200},
		{"responses", `{"model":"vision","max_output_tokens":1,"input":[{"role":"user","content":[{"type":"input_image","image_url":"` + url + `"},{"type":"input_text","text":"hello"}]}]}`, 200},
		{"chat/completions", `{"model":"vision","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,YWJj"}}]}]}`, 400},
	} {
		r := httptest.NewRequest("POST", "/v1/"+tc.route, strings.NewReader(tc.body))
		r.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		handler.ServeHTTP(w, r)
		if w.Code != tc.status {
			t.Fatalf("%s status %d: %s", tc.route, w.Code, w.Body.String())
		}
		if w.Code == 200 {
			var body struct {
				Usage struct {
					Input  int `json:"input_tokens"`
					Prompt int `json:"prompt_tokens"`
				}
			}
			if err := json.Unmarshal(w.Body.Bytes(), &body); err != nil || body.Usage.Input+body.Usage.Prompt < 128 {
				t.Fatalf("%s: %s", tc.route, w.Body.String())
			}
		}
	}
}

package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"mime/multipart"
	"net/http/httptest"
	"strings"
	"testing"

	engine "github.com/adrianliechti/wingman-engine"
)

type audioStub struct {
	task       string
	speech     engine.SpeechRequest
	transcribe engine.TranscribeRequest
}

func (s *audioStub) Task() string { return s.task }
func (s *audioStub) Synthesize(_ context.Context, req engine.SpeechRequest) (engine.SpeechResult, error) {
	s.speech = req
	if req.Input == "" {
		return engine.SpeechResult{}, engine.ErrInvalidRequest
	}
	if req.Input == "fail" {
		return engine.SpeechResult{}, errors.New("private backend path")
	}
	return engine.SpeechResult{Samples: []float32{-.5, 0, .25}, SampleRate: 24000, Watermarked: true}, nil
}
func (s *audioStub) Transcribe(_ context.Context, req engine.TranscribeRequest) (engine.Transcription, error) {
	s.transcribe = req
	if req.Language == "invalid" {
		return engine.Transcription{}, engine.ErrInvalidRequest
	}
	return engine.Transcription{Text: "Hallo!", Language: "de", Duration: 1, Segments: []engine.TranscriptSegment{{Start: .1, End: .9, Text: "Hallo!"}}}, nil
}

func TestSpeechAPI(t *testing.T) {
	stub := &audioStub{task: "speech"}
	h := audioHandler("test", stub)
	call := func(body string, status int) *httptest.ResponseRecorder {
		t.Helper()
		w := httptest.NewRecorder()
		r := httptest.NewRequest("POST", "/v1/audio/speech", strings.NewReader(body))
		r.Header.Set("Content-Type", "application/json")
		h.ServeHTTP(w, r)
		if w.Code != status {
			t.Fatalf("%d, want %d (%s)", w.Code, status, w.Body)
		}
		return w
	}
	w := call(`{"model":"test","voice":"default","input":"Hello!"}`, 200)
	if w.Header().Get("Content-Type") != "audio/wav" || !bytes.HasPrefix(w.Body.Bytes(), []byte("RIFF")) || stub.speech.Input != "Hello!" || !stub.speech.ModelSampling {
		t.Fatal("invalid WAV response")
	}
	file := engine.SpeechResult{Samples: make([]float32, 6*24000), SampleRate: 24000}
	voice := base64.StdEncoding.EncodeToString(file.WAV())
	pcm := call(`{"voice":"data:audio/wav;base64,`+voice+`","input":"Hi","response_format":"pcm"}`, 200)
	if pcm.Header().Get("Content-Type") != "audio/pcm" || !bytes.Equal(pcm.Body.Bytes(), w.Body.Bytes()[44:]) || len(stub.speech.Reference) != 6*24000 {
		t.Fatal("invalid PCM response or missing reference")
	}
	if !strings.Contains(call(`{"input":"Hi","stream_format":"sse"}`, 200).Body.String(), "speech.audio.delta") {
		t.Fatal("expected speech event")
	}
	for _, req := range []string{`{}`, `{"input":"Hi","voice":"file:///secret"}`, `{"voice":"https://example.org/voice.wav"}`, `{"input":"Hi","voice":"data:audio/wav;base64,YWJj"}`, `{"input":"Hi","speed":2}`, `{"input":"Hi","response_format":"bogus"}`, `{"input":"Hi","instructions":"sing"}`} {
		call(req, 400)
	}
	call(`{"model":"missing","input":"Hi"}`, 404)
	if strings.Contains(call(`{"input":"fail"}`, 502).Body.String(), "private backend path") {
		t.Fatal("leaked model error")
	}
}

func TestTranscriptionAPI(t *testing.T) {
	stub := &audioStub{task: "transcribe"}
	h := audioHandler("asr", stub)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/v1/models", nil))
	if w.Code != 200 || !strings.Contains(w.Body.String(), `"id":"asr"`) {
		t.Fatalf("models: %s", w.Body)
	}
	call := func(data []byte, format, language string, status int) string {
		t.Helper()
		var body bytes.Buffer
		m := multipart.NewWriter(&body)
		for k, v := range map[string]string{"model": "asr", "language": language, "response_format": format, "prompt": "Guten Tag"} {
			if err := m.WriteField(k, v); err != nil {
				t.Fatal(err)
			}
		}
		f, err := m.CreateFormFile("file", "speech.wav")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := f.Write(data); err != nil {
			t.Fatal(err)
		}
		if err := m.Close(); err != nil {
			t.Fatal(err)
		}
		r := httptest.NewRequest("POST", "/v1/audio/transcriptions", &body)
		r.Header.Set("Content-Type", m.FormDataContentType())
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != status {
			t.Fatalf("%d, want %d: %s", w.Code, status, w.Body)
		}
		return w.Body.String()
	}
	data := (engine.SpeechResult{Samples: make([]float32, 24000), SampleRate: 24000}).WAV()
	text := call(data, "verbose_json", "de", 200)
	if !strings.Contains(text, `"language":"de"`) || !strings.Contains(text, `"start":0.1,"end":0.9`) || !stub.transcribe.Timestamps || stub.transcribe.Prompt != "Guten Tag" || stub.transcribe.Language != "de" || len(stub.transcribe.Audio) != 16000 {
		t.Fatalf("bad transcript: %s", text)
	}
	if !strings.Contains(call(data, "srt", "de", 200), "00:00:00,100 --> 00:00:00,900") {
		t.Fatal("missing SRT timing")
	}
	if strings.TrimSpace(call(data, "text", "de", 200)) != "Hallo!" || stub.transcribe.Timestamps {
		t.Fatal("unexpected plain text")
	}
	call([]byte("RIFF"), "json", "de", 400)
	call(data, "json", "invalid", 400)
	call(data, "diarized_json", "de", 400)
}

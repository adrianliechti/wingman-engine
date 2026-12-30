package main

import (
	"context"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
	"github.com/coder/websocket"
	"github.com/coder/websocket/wsjson"
)

func TestRealtimeAPI(t *testing.T) {
	dir := t.TempDir()
	if err := testmodel.Realtime(dir); err != nil {
		t.Fatal(err)
	}
	model, err := engine.Open(dir, engine.Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	s := httptest.NewServer(audioHandler("asr", model))
	defer s.Close()
	url := "ws" + strings.TrimPrefix(s.URL, "http") + "/v1/realtime"

	t.Run("live", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		defer cancel()
		conn, _, err := websocket.Dial(ctx, url, nil)
		if err != nil {
			t.Fatal(err)
		}
		defer conn.CloseNow()
		send := func(event realtimeEvent) {
			t.Helper()
			if err := wsjson.Write(ctx, conn, event); err != nil {
				t.Fatal(err)
			}
		}
		type response struct{ Type, ID, Delta, Text, Error string }
		receive := func(kind string) response {
			t.Helper()
			var event response
			if err := wsjson.Read(ctx, conn, &event); err != nil || event.Type != kind {
				t.Fatalf("expected %s, got %+v, %v", kind, event, err)
			}
			return event
		}
		if receive("session.created").ID == "" {
			t.Fatal("no session ID")
		}
		send(realtimeEvent{Type: "session.update", Model: "asr", DelayMS: 80})
		send(realtimeEvent{Type: "input_audio_buffer.commit"})
		// The first piece must arrive before the remainder of the audio.
		send(realtimeEvent{Type: "input_audio_buffer.append", Audio: make([]byte, 2*(2*1280+40))})
		text := receive("transcription.delta").Delta
		send(realtimeEvent{Type: "input_audio_buffer.append", Audio: make([]byte, 2*1280)})
		text += receive("transcription.delta").Delta
		send(realtimeEvent{Type: "input_audio_buffer.commit", Final: true})
		for range 12 {
			text += receive("transcription.delta").Delta
		}
		if got := receive("transcription.done").Text; got != text || got != strings.Repeat("a", 14) {
			t.Fatalf("deltas %q, done %q", text, got)
		}
	})

	for _, tc := range []struct {
		name   string
		events []realtimeEvent
	}{
		{"wrong model", []realtimeEvent{{Type: "session.update", Model: "other"}}},
		{"missing input", []realtimeEvent{{Type: "input_audio_buffer.commit", Final: true}}},
		{"invalid delay", []realtimeEvent{{Type: "session.update", DelayMS: 123}, {Type: "input_audio_buffer.append", Audio: []byte{0, 0}}}},
		{"partial sample", []realtimeEvent{{Type: "input_audio_buffer.append", Audio: []byte{0, 0}}, {Type: "input_audio_buffer.append", Audio: []byte{0}}}},
		{"disconnect", []realtimeEvent{{Type: "input_audio_buffer.append", Audio: []byte{0, 0}}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			conn, _, err := websocket.Dial(ctx, url, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer conn.CloseNow()
			if _, _, err = conn.Read(ctx); err != nil {
				t.Fatal(err)
			}
			for _, event := range tc.events {
				if err := wsjson.Write(ctx, conn, event); err != nil {
					t.Fatal(err)
				}
			}
			if tc.name == "disconnect" {
				conn.CloseNow()
				if _, err := model.Transcribe(ctx, engine.TranscribeRequest{Audio: []float32{0}}); err != nil {
					t.Fatal(err)
				}
				return
			}
			var event struct{ Type, Code, Error string }
			if err := wsjson.Read(ctx, conn, &event); err != nil || event.Type != "error" || event.Code != "invalid_request" || event.Error == "" {
				t.Fatal(event, err)
			}
		})
	}
}

func TestWhisperHasNoRealtimeRoute(t *testing.T) {
	w := httptest.NewRecorder()
	audioHandler("whisper", &audioStub{task: "transcribe"}).ServeHTTP(w, httptest.NewRequest("GET", "/v1/realtime", nil))
	if w.Code != 404 {
		t.Fatal(w.Code)
	}
}

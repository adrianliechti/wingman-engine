package main

import (
	"context"
	"crypto/rand"
	"encoding/json/v2"
	"errors"
	"net/http"
	"strings"
	"time"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/coder/websocket"
)

type realtimeEvent struct {
	Type     string `json:"type"`
	Model    string `json:"model"`
	Language string `json:"language"`
	Prompt   string `json:"prompt"`
	DelayMS  int    `json:"delay_ms"`
	Audio    []byte `json:"audio"`
	Final    bool   `json:"final"`
}

// One transcription per connection, using the vLLM realtime event names.
// Read the first audio event before acquiring the engine. Subsequent reads
// are driven by inference, so an unbounded queue cannot grow behind it.
func (a *audioAPI) realtime(w http.ResponseWriter, r *http.Request) {
	conn, err := websocket.Accept(w, r, nil)
	if err != nil {
		return
	}
	defer conn.CloseNow()
	conn.SetReadLimit(1 << 20)
	ctx := r.Context()
	write := func(event map[string]any) bool {
		data, err := json.Marshal(event)
		if err != nil {
			return false
		}
		c, cancel := context.WithTimeout(ctx, 10*time.Second)
		defer cancel()
		return conn.Write(c, websocket.MessageText, data) == nil
	}
	fail := func(code, message string) {
		write(map[string]any{"type": "error", "code": code, "error": message})
	}
	if !write(map[string]any{"type": "session.created", "id": "sess-" + rand.Text(), "created": time.Now().Unix()}) {
		return
	}
	if name := r.URL.Query().Get("model"); name != "" && name != a.name {
		fail("invalid_request", "unknown model")
		return
	}
	var req engine.TranscribeRequest
	var count int
	read := func() ([]float32, error) {
		for {
			c, cancel := context.WithTimeout(ctx, 30*time.Second)
			kind, data, err := conn.Read(c)
			cancel()
			if err != nil {
				return nil, err
			}
			var e realtimeEvent
			if kind != websocket.MessageText || json.Unmarshal(data, &e) != nil {
				return nil, errors.New("expected a JSON event with valid base64 audio")
			}
			switch e.Type {
			case "session.update":
				if count != 0 || e.Model != "" && e.Model != a.name {
					return nil, errors.New("select the served model before sending audio")
				}
				req = engine.TranscribeRequest{Language: e.Language, Prompt: e.Prompt, DelayMS: e.DelayMS}
			case "input_audio_buffer.commit":
				if e.Final {
					if count == 0 {
						return nil, errors.New("missing audio")
					}
					return nil, nil
				}
			case "input_audio_buffer.append":
				if len(e.Audio) == 0 || len(e.Audio)%2 != 0 {
					return nil, errors.New("expected whole PCM16 samples")
				}
				count += len(e.Audio) / 2
				if count > 3600*engine.TranscriptionSampleRate {
					return nil, errors.New("audio exceeds one hour")
				}
				pcm := make([]float32, len(e.Audio)/2)
				audio.DecodePCM16(pcm, e.Audio)
				return pcm, nil
			default:
				return nil, errors.New("unknown realtime event")
			}
		}
	}
	first, err := read()
	if err != nil {
		fail("invalid_request", err.Error())
		return
	}
	var inputErr error
	chunks := func(yield func([]float32, error) bool) {
		for pcm := first; pcm != nil && yield(pcm, nil); {
			pcm, inputErr = read()
			if inputErr != nil {
				yield(nil, inputErr)
				return
			}
		}
	}
	var text strings.Builder
	for delta, err := range a.model.TranscribeStream(ctx, req, chunks) {
		if err != nil {
			if inputErr != nil || errors.Is(err, engine.ErrInvalidRequest) {
				fail("invalid_request", err.Error())
			} else if ctx.Err() == nil {
				fail("inference_error", modelError(err).Error())
			}
			return
		}
		if !write(map[string]any{"type": "transcription.delta", "delta": delta}) {
			return
		}
		text.WriteString(delta)
	}
	if write(map[string]any{"type": "transcription.done", "text": text.String()}) {
		conn.Close(websocket.StatusNormalClosure, "")
	}
}

package model

import (
	"context"
	"iter"
)

// Transcriber recognizes a complete recording.
type Transcriber interface {
	Model
	Transcribe(context.Context, TranscribeRequest) (Transcription, error)
}

// StreamingTranscriber can also accept incremental PCM and emit text deltas.
type StreamingTranscriber interface {
	Transcriber
	TranscribeStream(context.Context, TranscribeRequest, iter.Seq2[[]float32, error]) iter.Seq2[string, error]
}

// TranscribeRequest accepts mono 16 kHz samples. Whisper can use an ISO
// language code and prior transcript. Voxtral detects speech automatically
// and allows a transcription delay in milliseconds (zero uses the model default).
type TranscribeRequest struct {
	Audio            []float32
	Language, Prompt string
	Timestamps       bool
	DelayMS          int
}

type Transcription struct {
	Text     string              `json:"text"`
	Language string              `json:"language,omitempty"`
	Duration float64             `json:"duration"`
	Segments []TranscriptSegment `json:"segments,omitempty"`
}

type TranscriptSegment struct {
	Start float64 `json:"start"`
	End   float64 `json:"end"`
	Text  string  `json:"text"`
}

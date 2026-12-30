package model

import (
	"context"
	"iter"
)

// Synthesizer returns consecutive chunks of mono audio at one sample rate.
// Each chunk owns its samples. Ending iteration stops generation.
type Synthesizer interface {
	Model
	Synthesize(context.Context, SpeechRequest) iter.Seq2[Synthesis, error]
}

type Synthesis struct {
	Samples    []float32
	SampleRate int
}

// SpeechRequest selects a preset voice. MaxTokens counts 80 ms audio
// frames. Guidance defaults to 1.2 and Seed controls the acoustic noise.
type SpeechRequest struct {
	Input     string
	Voice     string
	MaxTokens int
	Guidance  float64
	Seed      uint64
}

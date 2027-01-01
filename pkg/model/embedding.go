package model

import (
	"context"
	"image"
)

// Embedder maps inputs to vectors in request order.
type Embedder interface {
	Model
	Embed(context.Context, EmbedRequest) (EmbedResult, error)
}

// VideoEmbedder selects zero-based frame indices for an entire video.
// They are in chronological order and may repeat for short clips.
// Sampling is independent of inference and can run concurrently.
type VideoEmbedder interface {
	Embedder
	VideoFrameIndices(total int) []int
}

// EmbeddingInput produces one vector. Clipstral takes one of text, image
// or pre-sampled video frames. Jina also accepts 16 kHz mono audio and
// fuses fields in text, image, video, audio order. Use Parts alone to
// specify another order or combine multiple images with Jina.
type EmbeddingInput struct {
	Text  string
	Image image.Image
	Video []image.Image
	FPS   float64
	Audio []float32
	Parts []EmbeddingInput
}

// EmbedRequest yields one vector per input. To batch independent photos,
// place each in its own Image input. Video frames share one vector.
type EmbedRequest struct {
	Inputs     []EmbeddingInput
	Task       string
	PromptName string
	Dimensions int
}

type EmbedResult struct {
	Embeddings  [][]float32 `json:"embeddings"`
	InputTokens int         `json:"input_tokens"`
}

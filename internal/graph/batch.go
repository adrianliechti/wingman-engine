package graph

import "context"

// DecodeRow advances one independent history by a single token.
// Logits is caller-owned storage for the complete vocabulary projection.
type DecodeRow struct {
	Session    Session
	Token, Pos int
	Logits     []float32
}

// BatchExecutor optionally groups a decode step across distinct sessions.
// Returning false, nil requests ordinary dispatch without changing any
// histories or outputs. An execution error may have touched every row.
type BatchExecutor interface {
	ForwardBatch(ctx context.Context, rows []DecodeRow) (handled bool, err error)
}

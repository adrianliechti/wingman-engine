package graph

import "context"

// MaxDecodeRows bounds the small multi-vector projection kernels and
// the scheduler's staging area for one submission.
const MaxDecodeRows = 8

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

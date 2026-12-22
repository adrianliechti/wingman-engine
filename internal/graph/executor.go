package graph

import "context"

// Executor owns the state for repeated evaluations of one program.
type Executor interface {
	// Forward overwrites the cache from pos and returns the last token's raw projection.
	Forward(ctx context.Context, ids []int, pos int) ([]float32, error)
	Checkpoint(save bool) error
	WindowCheckpoint(save bool) bool
	Close()
}

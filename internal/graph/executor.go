package graph

import "context"

// Session owns one decoder's history and checkpoints. The executor closes
// its bound session. The caller closes any sessions it keeps unbound.
type Session interface {
	Bytes() int64
	Close()
}

// Executor shares a program, weights and workspace across sessions. Only
// one session can be bound at a time, including during speculative decoding.
type Executor interface {
	Session() Session
	NewSession() (Session, error)
	BindSession(Session)

	// Forward overwrites the cache from pos and returns the last token's raw projection.
	Forward(ctx context.Context, ids []int, pos int) ([]float32, error)
	Checkpoint(save bool) error
	WindowCheckpoint(save bool) bool
	Close()
}

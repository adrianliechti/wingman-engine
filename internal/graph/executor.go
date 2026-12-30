package graph

import (
	"context"
	"io"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
)

// EncoderDevice provides the shared CPU and GPU operations for speech
// and embedding models. Each request borrows the device exclusively.
type EncoderDevice interface {
	SetContext(context.Context)
	Project(dst, x []float32, w checkpoint.Visual, in, out int) error
	LoRA(dst, x []float32, w checkpoint.Visual, a checkpoint.Adapter, in, out int) error
	GroupedAttention(q, k, v []float32, heads, kvHeads, d, window int, scale float32, causal bool) error
	Close()
}

// Session owns one decoder's history and checkpoints. The executor closes
// its bound session. The caller closes any sessions it keeps unbound.
type Session interface {
	Bytes() int64
	Close()
}

// Sampling describes a single draw from a device-resident projection.
// Reset starts a new completion's presence set with the input token.
type Sampling struct {
	TopK                             int
	Temperature, TopP, MinP, Uniform float64
	Scale, Cap, Penalty              float32
	Reset                            bool
}

type TokenSampler interface {
	ForwardToken(ctx context.Context, token, pos int, sample Sampling) (int, error)
}

// PrefixExecutor can skip the final projection for intermediate prompt
// slices. Tail counts later tokens before the next checkpoint or draw.
type PrefixExecutor interface {
	Prefill(ctx context.Context, ids []int, pos, tail int) error
}

// VectorSetter installs a per-request gain without reloading model weights.
type VectorSetter interface {
	SetVector(*Buffer, []float32) error
}

// Executor shares a program, weights and workspace across sessions. Only
// one session can be bound at a time, including during speculative decoding.
type Executor interface {
	Session() Session
	NewSession() (Session, error)
	BindSession(Session)
	// CopyPrefix installs the target history of an idle session. The return
	// value counts immutable bytes physically shared with the source.
	CopyPrefix(ctx context.Context, src PrefixSource) (int64, error)

	// Forward overwrites the cache from pos and returns the last token's raw projection.
	// AllRows programs instead return every output row in input order.
	Forward(ctx context.Context, ids []int, pos int) ([]float32, error)
	Checkpoint(save bool) error
	WindowCheckpoint(save bool) bool
	// Prompt checkpoints share linear history until the branch point.
	// Full snapshots also include those rows for use after a restart.
	HistoryBytes(tokens int, full bool) int64
	SaveHistory(ctx context.Context, w io.Writer, tokens int, full bool) error
	LoadHistory(ctx context.Context, r io.Reader, ids []int, full bool) error
	Close()
}

package engine

import (
	"context"
	"errors"
	"fmt"

	"github.com/adrianliechti/wingman-engine/internal/cpu"
	"github.com/adrianliechti/wingman-engine/internal/gpu"
	"github.com/adrianliechti/wingman-engine/internal/jina"
)

type EmbeddingInput = jina.EmbeddingInput
type EmbedRequest = jina.EmbedRequest
type EmbedResult = jina.EmbedResult
type RerankRequest = jina.RerankRequest
type RankingResult = jina.RankingResult
type RerankResult = jina.RerankResult
type DecisionRequest = jina.DecisionRequest
type DecisionQuestion = jina.DecisionQuestion
type DecisionAnswer = jina.DecisionAnswer
type DecisionResult = jina.DecisionResult

// ErrSourceWeights indicates that the model requires Options.Bits to be zero.
var ErrSourceWeights = errors.New("Jina embedding and ranking models require source weights (bits=0)")

func inspectJina(dir, arch string) (Report, error) {
	r := Report{Architecture: arch}
	m, err := jina.Open(dir)
	if err != nil {
		r.Reason = err.Error()
		return r, nil
	}
	r.Supported = true
	r.SourceBytes, r.Shards, r.Tensors = m.SourceBytes, m.Shards, m.Tensors
	r.ContextLimit = m.Limit
	if arch == jina.Omni {
		r.Image, r.Video, r.Audio, r.Embeddings = true, true, true, true
		r.Tasks, r.Dimensions = m.Tasks, m.Hidden
	} else {
		r.Reranking = true
		r.Dimensions = m.Hidden / 2
	}
	return r, nil
}

func openJina(dir string, c config, o Options) (*Engine, error) {
	if o.Bits != 0 {
		return nil, ErrSourceWeights
	}
	if o.ExpertBits != 0 || o.ExpertGroupSize != 0 || o.KVBits != 0 && o.KVBits != 32 {
		return nil, errors.New("Jina embedding and ranking models do not use routed experts or a quantized KV cache")
	}
	if o.MTP || o.DFlash2 != "" || o.DraftTokens != 0 || o.DraftTree {
		return nil, errors.New("speculative decoding requires a generative model")
	}
	m, err := jina.Open(dir)
	if err != nil {
		return nil, err
	}
	if o.Context != 0 {
		if o.Context < 2 || o.Context > m.Limit {
			return nil, fmt.Errorf("context must be between 2 and %d", m.Limit)
		}
		m.Limit = o.Context
	}
	if err = m.LoadTokenizer(dir); err != nil {
		return nil, err
	}
	switch o.Backend {
	case "", "cpu":
		m.Device = cpu.NewEncoderDevice(&m.Weights)
	case "metal", "cuda":
		m.Device, err = gpu.NewEncoderDevice(o.Backend)
		if err != nil {
			return nil, err
		}
	default:
		return nil, fmt.Errorf("unknown backend %q", o.Backend)
	}
	return &Engine{cfg: c, encoder: m, slot: make(chan struct{}, 1), limit: m.Limit}, nil
}

// Embed returns unit-normalized vectors in input order. The default task
// is retrieval with the document prompt and all embedding dimensions.
// Text-only prompts are truncated at the context limit. Media must fit.
func (e *Engine) Embed(ctx context.Context, req EmbedRequest) (EmbedResult, error) {
	if err := e.acquire(ctx, "embed"); err != nil {
		return EmbedResult{}, err
	}
	defer e.release()
	return e.encoder.Embed(ctx, req)
}

// Rerank scores passages jointly, retaining their original zero-based indexes.
// It uses up to 1024 query tokens and 8192 tokens from each passage.
func (e *Engine) Rerank(ctx context.Context, req RerankRequest) (RerankResult, error) {
	if err := e.acquire(ctx, "rerank"); err != nil {
		return RerankResult{}, err
	}
	defer e.release()
	return e.encoder.Rerank(ctx, req)
}

// Decide scores each question from its final prompt token. Reuse a shared
// prefix when the questions have the same state and system instructions.
func (e *Engine) Decide(ctx context.Context, req DecisionRequest) (DecisionResult, error) {
	if err := e.acquire(ctx, "decide"); err != nil {
		return DecisionResult{}, err
	}
	defer e.release()
	result := DecisionResult{Answers: make(map[string]DecisionAnswer)}
	for q, err := range jina.Prepare(e.tok, req, e.limit) {
		if err != nil {
			return DecisionResult{}, fmt.Errorf("%w: %v", ErrInvalidRequest, err)
		}
		if err := ctx.Err(); err != nil {
			return DecisionResult{}, err
		}
		shared, err := e.resume(ctx, q.IDs)
		if err != nil {
			e.resetPrefix()
			return DecisionResult{}, err
		}
		logits, err := e.advance(ctx, q.IDs[shared:], true)
		if err != nil {
			e.resetPrefix()
			return DecisionResult{}, err
		}
		answer, err := q.Answer(logits, e.cfg.Temperatures)
		if err != nil {
			e.resetPrefix()
			return DecisionResult{}, err
		}
		result.Answers[q.Name] = answer
		result.InputTokens += len(q.IDs)
	}
	return result, nil
}

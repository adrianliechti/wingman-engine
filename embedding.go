package engine

import (
	"context"
	"errors"
	"fmt"

	"github.com/adrianliechti/wingman-engine/internal/clipstral"
	"github.com/adrianliechti/wingman-engine/internal/jina"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

type EmbeddingInput = model.EmbeddingInput
type EmbedRequest = model.EmbedRequest
type EmbedResult = model.EmbedResult

func inspectEncoder(dir, arch string) (Report, error) {
	r := Report{Architecture: arch}
	if arch == clipstral.Architecture {
		m, err := clipstral.Open(dir)
		if err != nil {
			r.Reason = err.Error()
			return r, nil
		}
		r.Supported, r.Embeddings, r.Image, r.Video = true, true, true, true
		r.SourceBytes, r.Shards, r.Tensors = m.SourceBytes, m.Shards, m.Tensors
		r.Dimensions = m.Dimensions
		return r, nil
	}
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

func openEncoder(dir string, c config, o Options) (*Engine, error) {
	if o.Bits != 0 {
		return nil, ErrSourceWeights
	}
	if o.ExpertBits != 0 || o.ExpertGroupSize != 0 || o.KVBits != 0 && o.KVBits != 32 {
		return nil, errors.New("embedding and ranking models do not use routed experts or a quantized KV cache")
	}
	if o.MTP || o.DFlash2 != "" || o.DraftTokens != 0 || o.DraftTree {
		return nil, errors.New("speculative decoding requires a generative model")
	}
	if c.Type == clipstral.Architecture {
		if o.Context != 0 && o.Context < 2 {
			return nil, errors.New("context must be at least 2")
		}
		m, err := clipstral.Open(dir)
		if err != nil {
			return nil, err
		}
		m.Limit = o.Context
		if err = m.LoadTokenizer(dir); err != nil {
			return nil, err
		}
		m.Device, err = newEncoderDevice(o.Backend, &m.Weights)
		if err != nil {
			return nil, err
		}
		return &Engine{cfg: c, embedder: m, slot: make(chan struct{}, 1), limit: m.Limit}, nil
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
	m.Device, err = newEncoderDevice(o.Backend, &m.Weights)
	if err != nil {
		return nil, err
	}
	e := &Engine{cfg: c, slot: make(chan struct{}, 1), limit: m.Limit}
	if c.Jina == jina.Ranking {
		e.reranker = m
	} else {
		e.embedder = m
	}
	return e, nil
}

// Embed returns unit-normalized vectors in input order. Pass several photos
// as separate inputs in the same call to share the vision encoder work.
// Clipstral embeds each modality separately. Jina defaults to retrieval with the document prompt.
// Text-only prompts are truncated at the context limit. Media must fit.
func (e *Engine) Embed(ctx context.Context, req EmbedRequest) (EmbedResult, error) {
	live, err := e.acquireTask(ctx, "embed")
	if err != nil {
		return EmbedResult{}, err
	}
	defer e.releaseTask(live)
	return live.embedder.Embed(ctx, req)
}

// VideoFrameIndices returns the source frames to decode for EmbeddingInput.Video,
// in order and including repetitions. It returns nil for an empty video or
// a model without video embeddings. Pre-sampled inputs can go directly to Embed.
func (e *Engine) VideoFrameIndices(total int) []int {
	m, ok := e.embedder.(model.VideoEmbedder)
	if !ok || total <= 0 {
		return nil
	}
	return m.VideoFrameIndices(total)
}

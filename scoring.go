package engine

import (
	"context"
	"errors"

	"github.com/adrianliechti/wingman-engine/pkg/model"
)

type RerankRequest = model.RerankRequest
type RankingResult = model.RankingResult
type RerankResult = model.RerankResult
type DecisionRequest = model.DecisionRequest
type DecisionQuestion = model.DecisionQuestion
type DecisionAnswer = model.DecisionAnswer
type DecisionResult = model.DecisionResult

// Rerank scores passages jointly, retaining their original zero-based indexes.
// It uses up to 1024 query tokens and 8192 tokens from each passage.
func (e *Engine) Rerank(ctx context.Context, req RerankRequest) (RerankResult, error) {
	if err := e.acquire(ctx, "rerank"); err != nil {
		return RerankResult{}, err
	}
	defer e.release()
	return e.reranker.Rerank(ctx, req)
}

// Decide scores each question from its final prompt token. Reuse a shared
// prefix when the questions have the same state and system instructions.
func (e *Engine) Decide(ctx context.Context, req DecisionRequest) (DecisionResult, error) {
	if err := e.acquire(ctx, "decide"); err != nil {
		return DecisionResult{}, err
	}
	defer e.release()
	result, err := e.decider.Decide(ctx, req)
	if err != nil && !errors.Is(err, ErrInvalidRequest) {
		e.resetPrefix()
	}
	return result, err
}

func (e *Engine) scoreDecision(ctx context.Context, ids []int) ([]float32, error) {
	shared, err := e.resume(ctx, ids, nil)
	if err != nil {
		return nil, err
	}
	return e.advance(ctx, ids[shared:], true)
}

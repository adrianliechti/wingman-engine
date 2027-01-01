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
	live, err := e.acquireTask(ctx, "rerank")
	if err != nil {
		return RerankResult{}, err
	}
	defer e.releaseTask(live)
	return live.reranker.Rerank(ctx, req)
}

// Decide scores each question from its final prompt token. Reuse a shared
// prefix when the questions have the same state and system instructions.
func (e *Engine) Decide(ctx context.Context, req DecisionRequest) (DecisionResult, error) {
	live, err := e.acquireTask(ctx, "decide")
	if err != nil {
		return DecisionResult{}, err
	}
	defer e.releaseTask(live)
	result, err := live.decider.Decide(ctx, req)
	if err != nil && !errors.Is(err, ErrInvalidRequest) {
		live.resetPrefix()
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

package model

import "context"

// Reranker scores candidate documents for a query.
type Reranker interface {
	Model
	Rerank(context.Context, RerankRequest) (RerankResult, error)
}

type RerankRequest struct {
	Query            string   `json:"query"`
	Documents        []string `json:"documents"`
	Instruction      string   `json:"instruction,omitempty"`
	TopN             int      `json:"top_n,omitempty"`
	ReturnEmbeddings bool     `json:"return_embeddings,omitempty"`
}

type RankingResult struct {
	Index          int       `json:"index"`
	Document       string    `json:"document"`
	RelevanceScore float64   `json:"relevance_score"`
	Embedding      []float32 `json:"embedding,omitempty"`
}

type RerankResult struct {
	Results     []RankingResult `json:"results"`
	InputTokens int             `json:"input_tokens"`
}

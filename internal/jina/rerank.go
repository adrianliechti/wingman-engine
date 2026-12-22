package jina

import (
	"context"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"
)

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

func (m *Model) truncate(s string, limit int) (string, int) {
	ids := m.formatted(s)
	if len(ids) <= limit {
		return s, len(ids)
	}
	var b strings.Builder
	for _, id := range ids[:limit] {
		b.WriteString(m.tok.Piece(id))
	}
	return strings.ToValidUTF8(b.String(), "�"), limit
}

// Removing one marker can expose another across its boundary. Check the
// retained suffix on every '>' so even nested markers take linear time.
func stripMarkers(s string) string {
	if !strings.Contains(s, queryMarker) && !strings.Contains(s, docMarker) {
		return s
	}
	out := make([]byte, 0, len(s))
	for i := range len(s) {
		out = append(out, s[i])
		if s[i] != '>' {
			continue
		}
		for _, mark := range []string{docMarker, queryMarker} {
			if n := len(out) - len(mark); n >= 0 && string(out[n:]) == mark {
				out = out[:n]
				break
			}
		}
	}
	return string(out)
}

func rankingPrompt(query string, docs []string, instruction string) string {
	query = stripMarkers(query)
	var p strings.Builder
	p.WriteString(rankingPrefix)
	fmt.Fprintf(&p, "I will provide you with %d passages, each indicated by a numerical identifier. Rank the passages based on their relevance to query: %s\n", len(docs), query)
	if instruction != "" {
		fmt.Fprintf(&p, "<instruct>\n%s\n</instruct>\n", stripMarkers(instruction))
	}
	for i, doc := range docs {
		fmt.Fprintf(&p, "<passage id=\"%d\">\n%s%s\n</passage>\n", i, stripMarkers(doc), docMarker)
	}
	fmt.Fprintf(&p, "<query>\n%s%s\n</query><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", query, queryMarker)
	return p.String()
}

func cosine(x, y []float32) float64 {
	var xy, xx, yy float64
	for i, v := range x {
		a, b := float64(v), float64(y[i])
		xy += a * b
		xx += a * a
		yy += b * b
	}
	if xx == 0 || yy == 0 {
		return 0
	}
	return xy / math.Sqrt(xx*yy)
}

// Project only the passage and query marker rows, with ReLU between the
// two bias-free matrices. Causality lets us skip the trailing assistant turn.
func (r *run) rankBlock(ids []int, count int) ([][]float32, error) {
	doc, query := r.tok.Added[docMarker], r.tok.Added[queryMarker]
	var indices []int
	for i, id := range ids {
		if id == doc || id == query {
			indices = append(indices, i)
		}
	}
	if len(indices) != count+1 || ids[indices[count]] != query {
		return nil, fmt.Errorf("invalid ranking delimiters")
	}
	x, err := r.tokens(ids[:indices[count]+1])
	if err != nil {
		return nil, err
	}
	if err := r.forward(x, []int{len(x) / r.Hidden}); err != nil {
		return nil, err
	}
	h := r.Hidden
	selected := make([]float32, len(indices)*h)
	for i, index := range indices {
		copy(selected[i*h:][:h], x[index*h:])
	}
	y := r.linear(selected, r.projector[0], h)
	for i, v := range y {
		y[i] = max(0, v)
	}
	z := r.linear(y, r.projector[1], h/2)
	if r.err != nil {
		return nil, r.err
	}
	rows := make([][]float32, len(indices))
	for i := range rows {
		rows[i] = z[i*(h/2):][: h/2 : h/2]
	}
	return rows, nil
}

func (m *Model) Rerank(ctx context.Context, req RerankRequest) (RerankResult, error) {
	var result RerankResult
	if req.Query == "" || len(req.Documents) == 0 || req.TopN < 0 {
		return result, invalid("provide a query, documents and a nonnegative top_n")
	}
	r, err := m.start(ctx)
	if err != nil {
		return result, err
	}
	defer r.finish()
	query, qlen := m.truncate(req.Query, 1024)
	const maxDocs, maxDocLen = 125, 8192
	var vectors [][]float32
	combined := make([]float32, m.Hidden/2)
	// The reference reserves one full passage against the model's window.
	// A smaller caller limit should only split lists that cannot fit. In
	// particular, a 4K context can still jointly rank many short passages.
	for start := 0; start < len(req.Documents); {
		budget := min(m.Limit, m.cfg.Text.MaxLen-maxDocLen) - 2*qlen
		var docs []string
		for _, text := range req.Documents[start:] {
			if err := ctx.Err(); err != nil {
				return RerankResult{}, err
			}
			doc, n := m.truncate(text, maxDocLen)
			docs = append(docs, doc)
			budget -= n
			if len(docs) == maxDocs || budget <= 0 {
				break
			}
		}
		ids := m.formatted(rankingPrompt(query, docs, req.Instruction))
		if len(ids) > m.Limit && len(docs) > 1 {
			// Formatting adds separators and repeats the query. Find the
			// largest prefix that fits the actual formatted token budget.
			n := sort.Search(len(docs), func(i int) bool {
				return len(m.formatted(rankingPrompt(query, docs[:i+1], req.Instruction))) > m.Limit
			})
			docs = docs[:max(1, n)]
			ids = m.formatted(rankingPrompt(query, docs, req.Instruction))
		}
		if len(ids) > m.Limit {
			return RerankResult{}, invalid("ranking prompt has %d tokens, context limit is %d", len(ids), m.Limit)
		}
		rows, err := r.rankBlock(ids, len(docs))
		if err != nil {
			return RerankResult{}, err
		}
		q := rows[len(docs)]
		weight := 0.0
		for _, v := range rows[:len(docs)] {
			weight = max(weight, (1+cosine(q, v))/2)
		}
		for i, v := range q {
			combined[i] += float32(weight) * v
		}
		vectors = append(vectors, rows[:len(docs)]...)
		result.InputTokens += len(ids)
		start += len(docs)
	}
	// Cosine cancels the common denominator of the weighted average.
	for i, v := range vectors {
		score := cosine(combined, v)
		if math.IsNaN(score) {
			return RerankResult{}, fmt.Errorf("non-finite ranking score")
		}
		result.Results = append(result.Results, RankingResult{Index: i, Document: req.Documents[i], RelevanceScore: score})
	}
	sort.SliceStable(result.Results, func(i, j int) bool { return result.Results[i].RelevanceScore > result.Results[j].RelevanceScore })
	if req.TopN > 0 {
		result.Results = result.Results[:min(len(result.Results), req.TopN)]
	}
	if req.ReturnEmbeddings {
		for i, v := range result.Results {
			result.Results[i].Embedding = slices.Clone(vectors[v.Index])
		}
	}
	return result, nil
}

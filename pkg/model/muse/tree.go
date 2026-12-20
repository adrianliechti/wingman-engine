package muse

import (
	"errors"
	"math"
)

// The DFlash selector scores each of 16 possible successors for every
// predecessor, followed by the 16 token IDs for this depth.
const Candidates = 16
const EdgeWidth = Candidates * (Candidates + 1)

// DraftTree picks the most probable paths that fit in a verification
// batch. Each row records a token and its parent row. The anchor in row
// zero is already known. The target still samples the next token itself.
func DraftTree(edges []float32, anchor, vocab int) ([]int, []uint8, error) {
	n := len(edges) / EdgeWidth
	if n < 2 || n > 16 || len(edges) != n*EdgeWidth || anchor < 0 || anchor >= vocab {
		return nil, nil, errors.New("invalid DFlash-2 lattice")
	}
	tokens, parents := make([]int, n), make([]uint8, n)
	tokens[0] = anchor
	// Track the joint log probability of reaching each unused edge.
	// With at most 16 nodes a small array avoids a heap and sorting.
	var frontier [16][Candidates]float64
	var depth, rank [16]int
	var reach [16]float64
	for i := 1; i < n; i++ {
		node := i - 1
		start := (depth[node]+1)*EdgeWidth + rank[node]*Candidates
		scores := edges[start : start+Candidates]
		peak := scores[0]
		for _, x := range scores {
			peak = max(peak, x)
		}
		var z float64
		for _, x := range scores {
			z += math.Exp(float64(x - peak))
		}
		if !(z > 0) {
			return nil, nil, errors.New("non-finite DFlash-2 selector scores")
		}
		base := reach[node] - math.Log(z)
		for j, x := range scores {
			frontier[node][j] = base + float64(x-peak)
		}
		best := math.Inf(-1)
		var parent, candidate int
		for k := 0; k < i; k++ {
			for j, value := range frontier[k] {
				if value > best {
					best, parent, candidate = value, k, j
				}
			}
		}
		frontier[parent][candidate] = math.Inf(-1)
		depth[i], rank[i], reach[i] = depth[parent]+1, candidate, best
		id := edges[depth[i]*EdgeWidth+Candidates*Candidates+candidate]
		if !(id >= 0 && id < float32(vocab)) || id != float32(int(id)) {
			return nil, nil, errors.New("invalid DFlash-2 proposal")
		}
		tokens[i], parents[i] = int(id), uint8(parent)
	}
	return tokens, parents, nil
}

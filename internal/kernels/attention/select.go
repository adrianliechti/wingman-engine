package attention

import "slices"

// SelectKeys writes the positions of the top len(dst) scores in causal order.
// Earlier keys win ties at the cutoff.
func SelectKeys(dst, scores []float32) {
	sorted := slices.Clone(scores)
	slices.Sort(sorted)
	cutoff := sorted[len(scores)-len(dst)]
	ties := len(dst)
	for _, v := range scores {
		if v > cutoff {
			ties--
		}
	}
	j := 0
	for i, v := range scores {
		if v > cutoff || (v == cutoff && ties > 0) {
			dst[j] = float32(i)
			j++
			if v == cutoff {
				ties--
			}
		}
	}
}

// SelectBlocks writes the mask for complete four-token blocks and one
// extra entry for the current partial block, which is always visible.
func SelectBlocks(dst, scores []float32, budget int) {
	dst[len(scores)] = 1
	if len(scores) <= budget {
		for i := range scores {
			dst[i] = 1
		}
		return
	}
	sorted := slices.Clone(scores)
	slices.Sort(sorted)
	cutoff := sorted[len(scores)-budget]
	for i, v := range scores {
		dst[i] = 0
		if v > cutoff {
			dst[i] = 1
			budget--
		}
	}
	for i, v := range scores {
		if budget > 0 && v == cutoff {
			dst[i] = 1
			budget--
		}
	}
}

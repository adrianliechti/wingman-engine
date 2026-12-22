package gpu

// Restrict only the predictor head for text using the early BPE merges.
// As in ds4's Qwen4 policy, two uncommon tokens in the last 32 restore
// the full vocabulary. Target verification always scores every token.
func proposalRows(limit, special, vocab int, prefix []int, last int) int {
	if limit <= 0 || limit >= vocab {
		return vocab
	}
	uncommon := 0
	for i := 0; i < 32; i++ {
		if last >= limit && last < special {
			uncommon++
			if uncommon == 2 {
				return vocab
			}
		}
		if i >= len(prefix) {
			break
		}
		last = prefix[len(prefix)-1-i]
	}
	return limit
}

package gpu

import (
	"testing"
)

func TestProposalRows(t *testing.T) {
	const common = 98304
	const special = 248044
	const vocab = 248320
	for _, tc := range []struct {
		ids        []int
		last, want int
	}{
		{nil, 0, common},
		{[]int{common}, common + 1, vocab},
		{[]int{special, special + 1}, common, common},
		{append([]int{common}, make([]int, 31)...), common, common},
		{append([]int{common}, make([]int, 30)...), common, vocab},
	} {
		if got := proposalRows(common, special, vocab, tc.ids, tc.last); got != tc.want {
			t.Fatalf("prefix %v last %d selected %d rows, want %d", tc.ids, tc.last, got, tc.want)
		}
	}
}

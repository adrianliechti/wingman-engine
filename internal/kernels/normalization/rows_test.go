package normalization

import (
	"slices"
	"testing"
)

func TestRowsInPlace(t *testing.T) {
	gain := []float32{2, 3}
	for _, tc := range []struct{ gain, bias, want []float32 }{
		{nil, nil, []float32{-1, 1, 1, -1}},
		{gain, nil, []float32{-2, 3, 2, -3}},
		{gain, []float32{3, -1}, []float32{1, 2, 5, -4}},
	} {
		x := []float32{-1, 1, 2, -2}
		if tc.bias != nil {
			for i := range x {
				x[i] += 10
			}
		}
		Rows(x, x, tc.gain, tc.bias, 2, 0)
		if !slices.Equal(x, tc.want) {
			t.Errorf("got %v, want %v", x, tc.want)
		}
	}
}

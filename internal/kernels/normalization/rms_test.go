package normalization

import (
	"math"
	"slices"
	"testing"
)

func TestRMSGains(t *testing.T) {
	gain := []float32{2, 3}
	for _, tc := range []struct {
		rms  RMS
		gain []float32
		want []float32
	}{
		{RMS{Centered: true}, gain, []float32{-3, 4}},
		{RMS{QueryScale: 0.25}, gain, []float32{-.5, .75}},
		{RMS{QueryScale: 2}, nil, []float32{-2, 2}},
		{RMS{Epsilon: 12}, nil, []float32{-.5, .5}},
	} {
		x := []float32{-2, 2}
		tc.rms.Row(x, x, tc.gain)
		if !slices.Equal(x, tc.want) {
			t.Errorf("%+v with gain %v gave %v, want %v", tc.rms, tc.gain, x, tc.want)
		}
	}
}

func TestL2InPlace(t *testing.T) {
	x := []float32{3, 4}
	L2(x, x)
	if !(math.Abs(float64(x[0])-.6) < 1e-6 && math.Abs(float64(x[1])-.8) < 1e-6) {
		t.Fatalf("normalized row = %v, want [0.6 0.8]", x)
	}
	clear(x)
	L2(x, x)
	if x[0] != 0 || x[1] != 0 {
		t.Fatalf("zero row = %v", x)
	}
}

package vision

import (
	"context"
	"image"
	"image/color"
	"image/draw"
	"math"
	"slices"
	"testing"
)

func TestTemporalLayouts(t *testing.T) {
	solid := func(c color.RGBA) image.Image {
		src := image.NewRGBA(image.Rect(11, 21, 13, 23))
		draw.Draw(src, src.Bounds(), image.NewUniform(c), image.Point{}, draw.Src)
		return src
	}
	f := Frame{solid(color.RGBA{255, 0, 0, 255}), solid(color.RGBA{0, 255, 0, 255}), 1, 1}
	for kind, want := range map[string][]float32{Qwen: {1, -1, -1, 1, -1, -1}, Muse: {1, -1, -1, -1, 1, -1}} {
		e := Encoder{kind: kind, patch: 1, patches: linear{in: 6}}
		got := e.patchify(f)
		for i := range 4 {
			if !slices.Equal(got[i*6:][:6], want) {
				t.Fatal(kind, got)
			}
		}
	}
}

func TestGridAndPadding(t *testing.T) {
	for _, tc := range []struct {
		kind                   string
		p, width, height, x, y int
	}{
		{Inkling, 20, 41, 39, 2, 1}, {Muse, 14, 112, 56, 4, 2}, {Qwen, 16, 128, 128, 8, 8},
		{Mistral, 14, 3080, 1540, 55, 28},
	} {
		e := Encoder{kind: tc.kind, patch: tc.p}
		src := image.NewGray(image.Rect(0, 0, tc.width, tc.height))
		f, err := e.Frame(src, src, false)
		if err != nil || f.Width != tc.x || f.Height != tc.y {
			t.Fatal(tc, f.Width, f.Height, err)
		}
		if tc.kind == Inkling {
			p := e.pixels(src, 80, 40)
			if p[0] != -1 || p[40*3] != -1 || p[41*3] >= -1 || p[39*80*3] >= -1 {
				t.Fatal("expected padding on bottom and right")
			}
		}
	}
}

func TestAttentionRegions(t *testing.T) {
	e := Encoder{kind: Muse, hidden: 4, heads: 1}
	w := workspace{ctx: context.Background(), Encoder: &e}
	// With zero queries attention is uniform, including future patches,
	// and rows from other frames or windows cannot contribute.
	q := make([]float32, 16)
	v := []float32{1, 2, 3, 4, 11, 12, 13, 14, 3, 4, 5, 6, 13, 14, 15, 16}
	got := w.attend(q, q, v, make([]rotation, 8), [][]int{{0, 2}, {1, 3}})
	want := []float32{2, 3, 4, 5, 12, 13, 14, 15, 2, 3, 4, 5, 12, 13, 14, 15}
	if !slices.Equal(got, want) {
		t.Fatal(got)
	}
}

func TestRotaryAxes(t *testing.T) {
	for _, tc := range []struct {
		kind string
		a, b float64
	}{{Qwen, 2, 3}, {Muse, 4, 3}, {Inkling, 4, 3}, {Mistral, 2, .3}} {
		e := Encoder{kind: tc.kind}
		r := make([]rotation, 4)
		e.rotary(r, 3, 2)
		if math.Abs(float64(r[0].sin)-math.Sin(tc.a)) > 1e-6 || math.Abs(float64(r[2].sin)-math.Sin(tc.b)) > 1e-6 {
			t.Fatal(tc, r)
		}
	}
}

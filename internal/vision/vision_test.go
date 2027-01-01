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

func TestPhotoResize(t *testing.T) {
	// Hide the concrete image type to exercise the sequential conversion
	// on the same pixels. Include a crop with odd chroma sample boundaries.
	bounds := image.Rect(3, 5, 505, 346)
	yuv := image.NewYCbCr(bounds, image.YCbCrSubsampleRatio420)
	for i := range yuv.Y {
		yuv.Y[i] = byte(i)
	}
	for i := range yuv.Cb {
		yuv.Cb[i], yuv.Cr[i] = byte(i*17), byte(i*11)
	}
	rgba := image.NewRGBA(bounds)
	draw.Draw(rgba, bounds, yuv, bounds.Min, draw.Src)
	alpha := image.NewNRGBA(bounds)
	for i := range alpha.Pix {
		alpha.Pix[i] = byte(i * 7)
	}
	for _, e := range []Encoder{{kind: Mistral, clipstral: true}, {kind: Qwen, omni: true}} {
		for _, src := range []image.Image{yuv, rgba, alpha} {
			got := e.pixels(src, 120, 80)
			want := e.pixels(struct{ image.Image }{src}, 120, 80)
			if !slices.Equal(got, want) {
				t.Errorf("%s: parallel resize changed %T", e.kind, src)
			}
		}
	}
}

func TestByteImageResize(t *testing.T) {
	// Torchvision bicubic antialiasing on byte inputs, including overshoot
	// at a sharp edge and rounding between horizontal and vertical passes.
	src := image.NewGray(image.Rect(0, 0, 3, 2))
	copy(src.Pix, []byte{0, 241, 32, 131, 254, 13})
	for _, encoder := range []Encoder{{kind: Qwen, omni: true}, {kind: Gemma}} {
		for _, tc := range []struct {
			w, h int
			want []byte
		}{
			{5, 4, []byte{0, 86, 240, 117, 17, 25, 113, 244, 113, 13, 97, 166, 251, 106, 3, 133, 193, 255, 102, 0}},
			{2, 1, []byte{139, 109}},
		} {
			pixels := encoder.pixels(src, tc.w, tc.h)
			for i, want := range tc.want {
				if got := (pixels[3*i] + 1) * 127.5; math.Abs(float64(got)-float64(want)) > 0.0001 {
					t.Errorf("%s %dx%d pixel %d: got %g want %d", encoder.kind, tc.w, tc.h, i, got, want)
				}
			}
		}
	}
}

func TestTemporalLayouts(t *testing.T) {
	solid := func(c color.RGBA) image.Image {
		src := image.NewRGBA(image.Rect(11, 21, 13, 23))
		draw.Draw(src, src.Bounds(), image.NewUniform(c), image.Point{}, draw.Src)
		return src
	}
	f := Frame{solid(color.RGBA{255, 0, 0, 255}), solid(color.RGBA{0, 255, 0, 255}), 1, 1}
	for kind, want := range map[string][]float32{Qwen: {1, -1, -1, 1, -1, -1}, Muse: {1, -1, -1, -1, 1, -1}} {
		e := Encoder{kind: kind, patch: 1, patches: Linear{In: 6}}
		got := make([]float32, 4*e.patches.In)
		e.patchify(got, f)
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
		{Mistral, 14, 3080, 1540, 55, 28}, {Gemma, 16, 112, 160, 14, 20},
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

func TestVideoGrid(t *testing.T) {
	// Processor outputs for exact pooling boundaries, odd clip lengths,
	// narrow frames and clips larger than the total pixel budget.
	for _, tc := range []struct {
		kind          string
		w, h, n, x, y int
	}{
		{Gemma, 112, 160, 1, 7, 10},
		{Qwen, 96, 144, 5, 3, 4},
		{Qwen, 16, 164, 12, 1, 10},
		{Qwen, 1920, 1080, 31, 36, 20},
	} {
		e := Encoder{kind: tc.kind, patch: 16, omni: tc.kind == Qwen}
		src := image.NewGray(image.Rect(0, 0, tc.w, tc.h))
		f, err := e.VideoFrame(src, src, tc.n)
		if err != nil || f.Width != tc.x || f.Height != tc.y {
			t.Errorf("%v got %dx%d: %v", tc, f.Width, f.Height, err)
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
	got := w.attend(q, q, v, make([]Rotation, 8), [][]int{{0, 2}, {1, 3}})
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
		r := make([]Rotation, 4)
		e.rotary(r, 3, 2)
		if math.Abs(float64(r[0].Sin)-math.Sin(tc.a)) > 1e-6 || math.Abs(float64(r[2].Sin)-math.Sin(tc.b)) > 1e-6 {
			t.Fatal(tc, r)
		}
	}
}

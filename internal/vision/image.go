package vision

import (
	"fmt"
	"image"
	"image/draw"
	"math"
)

// Frame describes one temporal patch. Width and Height count merged
// language tokens. A still or the odd final frame is repeated in time.
type Frame struct {
	A, B          image.Image
	Width, Height int
}

func (e *Encoder) Frame(a, b image.Image, video bool) (Frame, error) {
	if a == nil || b == nil || a.Bounds().Empty() || a.Bounds().Size() != b.Bounds().Size() {
		return Frame{}, fmt.Errorf("expected nonempty frames of equal size")
	}
	w, h := a.Bounds().Dx(), a.Bounds().Dy()
	if w > 32768 || h > 32768 || w*h > 64<<20 {
		return Frame{}, fmt.Errorf("image dimensions %dx%d exceed limit", w, h)
	}
	size := e.patch * 2
	x, y := float64(w)/float64(size), float64(h)/float64(size)
	var cols, rows int
	switch e.kind {
	case Inkling:
		cols, rows = int(math.Ceil(x)), int(math.Ceil(y))
		if cols*rows > 16384 {
			return Frame{}, fmt.Errorf("Inkling image exceeds 16384 tokens")
		}
	case Mistral:
		scale := max(1, float64(max(w, h))/1540)
		cols = (max(1, int(math.RoundToEven(float64(w)/scale))) + size - 1) / size
		rows = (max(1, int(math.RoundToEven(float64(h)/scale))) + size - 1) / size
	case Qwen:
		if max(x, y) > 200*min(x, y) {
			return Frame{}, fmt.Errorf("Qwen image aspect ratio exceeds 200")
		}
		lo, hi := 64, 1024
		if video {
			lo, hi = 4, 256
		}
		cols, rows = max(1, int(math.RoundToEven(x))), max(1, int(math.RoundToEven(y)))
		if cols*rows > hi {
			scale := math.Sqrt(float64(hi) / (x * y))
			cols, rows = max(1, int(x*scale)), max(1, int(y*scale))
		} else if cols*rows < lo {
			scale := math.Sqrt(float64(lo) / (x * y))
			cols, rows = int(math.Ceil(x*scale)), int(math.Ceil(y*scale))
		}
	case Muse:
		limit := 4096
		if video {
			limit = 256
		}
		if x*y > float64(limit) {
			scale := math.Sqrt(float64(limit) / (x * y))
			x, y = x*scale, y*scale
		}
		best := math.Inf(1)
		for _, r := range []int{int(y), int(math.Ceil(y))} {
			for _, c := range []int{int(x), int(math.Ceil(x))} {
				if c*r == 0 || c*r > limit {
					continue
				}
				if diff := math.Abs(float64(r)/float64(c) - y/x); diff < best {
					cols, rows, best = c, r, diff
				}
			}
		}
		if cols == 0 {
			return Frame{}, fmt.Errorf("Muse image aspect ratio exceeds token budget")
		}
	}
	return Frame{a, b, cols, rows}, nil
}

type tap struct {
	index  int
	weight float32
}

// Separable antialiasing filters. The trained processors use area (Pixtral),
// Lanczos (Muse), or bicubic (Qwen). Inkling pads the original image.
func filter(src, dst int, kind string) [][]tap {
	table := make([][]tap, dst)
	scale := float64(src) / float64(dst)
	radius := 2.0
	if kind == Muse {
		radius = 3
	}
	kernel := func(x float64) float64 {
		if x == 0 {
			return 1
		}
		if x >= radius {
			return 0
		}
		if kind == Muse {
			t := math.Pi * x
			return 3 * math.Sin(t) * math.Sin(t/3) / (t * t)
		}
		if x < 1 {
			return (1.5*x-2.5)*x*x + 1
		}
		return ((-0.5*x+2.5)*x-4)*x + 2
	}
	for i := range dst {
		if src == dst || kind == Inkling {
			if i < src {
				table[i] = []tap{{i, 1}}
			}
			continue
		}
		left := float64(i) * scale
		center := left + scale/2 - 0.5
		width := max(1, scale)
		var total float32
		for j := max(0, int(center-radius*width)); j < min(src, int(center+radius*width)+1); j++ {
			weight := kernel(math.Abs(float64(j)-center) / width)
			if kind == Mistral {
				weight = max(0, min(left+scale, float64(j+1))-max(left, float64(j)))
			}
			if weight != 0 {
				table[i] = append(table[i], tap{j, float32(weight)})
				total += float32(weight)
			}
		}
		for k := range table[i] {
			table[i][k].weight /= total
		}
	}
	return table
}

func (e *Encoder) pixels(src image.Image, w, h int) []float32 {
	b := src.Bounds()
	fx, fy := filter(b.Dx(), w, e.kind), filter(b.Dy(), h, e.kind)
	row := image.NewRGBA(image.Rect(0, 0, b.Dx(), 1))
	temp := make([]float32, 3*w*b.Dy())
	for y := range b.Dy() {
		draw.Draw(row, row.Bounds(), image.White, image.Point{}, draw.Src)
		draw.Draw(row, row.Bounds(), src, b.Min.Add(image.Pt(0, y)), draw.Over)
		for x, taps := range fx {
			dst := temp[(y*w+x)*3:][:3]
			for _, t := range taps {
				for c := range 3 {
					dst[c] += float32(row.Pix[4*t.index+c]) * t.weight
				}
			}
		}
	}
	mean := [3]float32{.5, .5, .5}
	std := mean
	if e.kind == Mistral {
		mean = [3]float32{.48145466, .4578275, .40821073}
		std = [3]float32{.26862954, .26130258, .27577711}
	}
	out := make([]float32, 3*w*h)
	for y, taps := range fy {
		for x := range w {
			for c := range 3 {
				var v float32
				for _, t := range taps {
					v += temp[(t.index*w+x)*3+c] * t.weight
				}
				v = min(255, max(0, v))
				if len(taps) == 0 || len(fx[x]) == 0 {
					v = -1
				}
				out[(y*w+x)*3+c] = (v/255 - mean[c]) / std[c]
			}
		}
	}
	return out
}

func (e *Encoder) patchify(f Frame) []float32 {
	p := e.patch
	w, h := 2*f.Width*p, 2*f.Height*p
	patches := make([]float32, 4*f.Width*f.Height*e.patches.in)
	frames := []image.Image{f.A}
	if e.Video() {
		frames = append(frames, f.B)
	}
	for t, frame := range frames {
		pixels := e.pixels(frame, w, h)
		for y := range h {
			for x := range w {
				row := (y/p)*(w/p) + x/p
				for c := range 3 {
					i := (y%p)*p + x%p
					switch e.kind {
					case Qwen:
						i += (2*c + t) * p * p
					case Muse:
						i += (3*t + c) * p * p
					case Mistral:
						i += c * p * p
					case Inkling:
						i = i*3 + c
					}
					patches[row*e.patches.in+i] = pixels[(y*w+x)*3+c]
				}
			}
		}
	}
	return patches
}

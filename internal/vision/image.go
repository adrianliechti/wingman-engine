package vision

import (
	"fmt"
	"image"
	"image/draw"
	"math"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

// Frame describes one temporal patch. Width and Height count merged
// language tokens. A still or the odd final frame is repeated in time.
type Frame struct {
	A, B          image.Image
	Width, Height int
}

// FrameIndices spaces count samples across the first and last source frames.
// Processors round either down or to the nearest frame. Divide before
// multiplying so a large source frame count cannot overflow an index.
func FrameIndices(total, count int, nearest bool) []int {
	if total <= 0 || count <= 0 {
		return nil
	}
	steps := max(1, count-1)
	stride, remainder := (total-1)/steps, (total-1)%steps
	bias := 0
	if nearest {
		bias = steps / 2
	}
	indices := make([]int, count)
	for i := range indices {
		indices[i] = i*stride + (i*remainder+bias)/steps
	}
	return indices
}

func (e *Encoder) Frame(a, b image.Image, video bool) (Frame, error) {
	return e.frame(a, b, video, 0)
}

// VideoFrame uses the whole clip's pixel budget for Omni's temporal pairs.
func (e *Encoder) VideoFrame(a, b image.Image, frames int) (Frame, error) {
	return e.frame(a, b, true, frames)
}

func (e *Encoder) frame(a, b image.Image, video bool, frames int) (Frame, error) {
	if a == nil || b == nil || a.Bounds().Empty() || a.Bounds().Size() != b.Bounds().Size() {
		return Frame{}, fmt.Errorf("expected nonempty frames of equal size")
	}
	w, h := a.Bounds().Dx(), a.Bounds().Dy()
	if w > 32768 || h > 32768 || w*h > 64<<20 {
		return Frame{}, fmt.Errorf("image dimensions %dx%d exceed limit", w, h)
	}
	size := e.patch * e.mergeSize()
	x, y := float64(w)/float64(size), float64(h)/float64(size)
	var cols, rows int
	switch e.kind {
	case Gemma:
		budget := 280
		if video {
			budget = 70
		}
		// Scale the pixel dimensions before dividing by the pooling
		// stride. Premature rounding can discard a whole row or column.
		scale := math.Sqrt(float64(budget*size*size) / float64(w*h))
		cols, rows = int(float64(w)*scale/float64(size)), int(float64(h)*scale/float64(size))
		if cols == 0 {
			cols, rows = 1, min(budget, h/w)
		}
		if rows == 0 {
			cols, rows = min(budget, w/h), 1
		}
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
		lo, hi, temporal := 64, 1024, 1
		if video && e.omni && frames > 0 {
			// Apply the pixel budget to the full clip, including a
			// repeated final frame. Per-frame rounding changes the grid.
			// processor_config.json specifies 4,096 to 25,165,824
			// pixels for video, in units of 32×32 merged patches.
			lo, hi, temporal = 4, 24576, 2*((frames+1)/2)
			if min(w, h) < size {
				scale := float64(size) / float64(min(w, h))
				x = math.Floor(float64(w)*scale) / float64(size)
				y = math.Floor(float64(h)*scale) / float64(size)
			}
		} else if video {
			lo, hi = 4, 256
		} else if e.omni {
			lo, hi = 256, 1280
		}
		if max(x, y) > 200*min(x, y) {
			return Frame{}, fmt.Errorf("Qwen image aspect ratio exceeds 200")
		}
		cols, rows = max(1, int(math.RoundToEven(x))), max(1, int(math.RoundToEven(y)))
		area := float64(temporal) * x * y
		if temporal*cols*rows > hi {
			if e.omni {
				scale := math.Sqrt(area / float64(hi))
				cols, rows = max(1, int(x/scale)), max(1, int(y/scale))
			} else {
				scale := math.Sqrt(float64(hi) / area)
				cols, rows = max(1, int(x*scale)), max(1, int(y*scale))
			}
		} else if temporal*cols*rows < lo {
			scale := math.Sqrt(float64(lo) / area)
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
// Lanczos (Muse), or bicubic (Qwen and Gemma). Inkling pads the original image.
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

// The Gemma and Omni processors resize byte images before rescaling.
// Each axis uses signed 16-bit filter coefficients and rounds its result
// to a byte. Keeping fractional pixels changes the patch embeddings.
func byteFilter(table [][]tap) {
	var peak float64
	for _, taps := range table {
		for _, t := range taps {
			peak = max(peak, float64(t.weight))
		}
	}
	scale := 1.0
	for scale < 1<<22 && math.Round(2*peak*scale) < 1<<15 {
		scale *= 2
	}
	for _, taps := range table {
		for i, t := range taps {
			taps[i].weight = float32(math.Round(float64(t.weight)*scale) / scale)
		}
	}
}

// When either axis grows, OpenCV INTER_AREA uses two taps on both axes.
// Derive the source pixel from the reciprocal resize factor, as OpenCV
// does. On an exact pixel boundary even a one-ulp difference can pick
// the other source row.
func areaUpscale(src, dst int) [][]tap {
	table := make([][]tap, dst)
	ratio := float64(dst) / float64(src)
	scale := 1 / ratio
	for i := range table {
		j := int(float64(i) * scale)
		f := float32(float64(i+1) - float64(j+1)*ratio)
		if f <= 0 || j+1 >= src {
			table[i] = []tap{{j, 1}}
			continue
		}
		f -= float32(int(f))
		table[i] = []tap{{j, 1 - f}, {j + 1, f}}
	}
	return table
}

func (e *Encoder) pixels(src image.Image, w, h int) []float32 {
	b := src.Bounds()
	var fx, fy [][]tap
	if e.clipstral && (b.Dx() < w || b.Dy() < h) {
		fx, fy = areaUpscale(b.Dx(), w), areaUpscale(b.Dy(), h)
	} else {
		fx, fy = filter(b.Dx(), w, e.kind), filter(b.Dy(), h, e.kind)
	}
	bytePixels := e.kind == Gemma || e.omni
	if bytePixels {
		byteFilter(fx)
		byteFilter(fy)
	}
	// Read standard photo buffers in independent strips. Custom images
	// may have a stateful At method, so keep their reads sequential.
	strips, opaque := 1, false
	switch im := src.(type) {
	case *image.YCbCr, *image.Gray:
		strips, opaque = 12, true
	case *image.RGBA:
		strips, opaque = 12, im.Opaque()
	case *image.NRGBA:
		strips = 12
	}
	strips = min(strips, b.Dy(), 1+b.Dx()*b.Dy()/(64<<10))
	temp := make([]float32, 3*w*b.Dy())
	dense.Parallel(strips, b.Dx()*b.Dy()/strips, func(i int) {
		var row draw.Image
		var pixels []byte
		op := draw.Src
		if e.clipstral && !opaque {
			// PIL convert("RGB") ignores alpha.
			r := image.NewNRGBA(image.Rect(0, 0, b.Dx(), 1))
			row, pixels = r, r.Pix
		} else {
			// image/draw has a fast YCbCr conversion into RGBA.
			r := image.NewRGBA(image.Rect(0, 0, b.Dx(), 1))
			row, pixels = r, r.Pix
			if !opaque {
				op = draw.Over
			}
		}
		for y := i * b.Dy() / strips; y < (i+1)*b.Dy()/strips; y++ {
			if op == draw.Over {
				draw.Draw(row, row.Bounds(), image.White, image.Point{}, draw.Src)
			}
			draw.Draw(row, row.Bounds(), src, b.Min.Add(image.Pt(0, y)), op)
			for x, taps := range fx {
				dst := temp[(y*w+x)*3:][:3]
				for _, t := range taps {
					for c := range 3 {
						dst[c] += float32(pixels[4*t.index+c]) * t.weight
					}
				}
				if bytePixels {
					for c, v := range dst {
						dst[c] = float32(int(min(255, max(0, v)) + 0.5))
					}
				}
			}
		}
	})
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
				if bytePixels {
					v = float32(int(v + 0.5))
				}
				if len(taps) == 0 || len(fx[x]) == 0 {
					v = -1
				}
				out[(y*w+x)*3+c] = (v/255 - mean[c]) / std[c]
			}
		}
	}
	return out
}

func (e *Encoder) patchify(patches []float32, f Frame) {
	p := e.patch
	merge := e.mergeSize()
	w, h := merge*f.Width*p, merge*f.Height*p
	frames := []image.Image{f.A}
	if e.kind == Qwen || e.kind == Muse {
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
					case Inkling, Gemma:
						i = i*3 + c
					}
					patches[row*e.patches.In+i] = pixels[(y*w+x)*3+c]
				}
			}
		}
	}
}

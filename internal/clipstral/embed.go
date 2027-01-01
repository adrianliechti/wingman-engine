package clipstral

import (
	"context"
	"fmt"
	"image"
	"math"
	"slices"
	"unicode/utf8"

	"github.com/adrianliechti/wingman-engine/internal/kernels/normalization"
	"github.com/adrianliechti/wingman-engine/internal/vision"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

func invalid(format string, args ...any) error {
	return fmt.Errorf("%w: %s", model.ErrInvalidRequest, fmt.Sprintf(format, args...))
}

// The video processor rounds to the nearest frame and repeats short clips.
func (*Model) VideoFrameIndices(total int) []int {
	return vision.FrameIndices(total, videoFrames, true)
}

func (m *Model) norm(x []float32, n vision.Norm, eps float32) error {
	gain, err := m.Weights.Read(n.Gain)
	if err != nil {
		return err
	}
	bias, err := m.Weights.Read(n.Bias)
	if err != nil {
		return err
	}
	normalization.Rows(x, x, gain, bias, len(gain), eps)
	return nil
}

// Project the pooled rows together, then normalize each vector separately.
func (m *Model) project(x []float32, l vision.Linear, result *model.EmbedResult) error {
	y := make([]float32, len(x)/l.In*l.Out)
	if err := m.Device.Project(y, x, l.Weight, l.In, l.Out); err != nil {
		return err
	}
	for len(y) > 0 {
		row := y[:l.Out:l.Out]
		y = y[l.Out:]
		var ss float64
		for _, v := range row {
			ss += float64(v) * float64(v)
		}
		if ss == 0 || math.IsNaN(ss) || math.IsInf(ss, 0) {
			return fmt.Errorf("invalid Clipstral embedding")
		}
		scale := float32(1 / math.Sqrt(ss))
		for i := range row {
			row[i] *= scale
		}
		result.Embeddings = append(result.Embeddings, row)
	}
	return nil
}

func rotation(pos, i, n int, theta float64) vision.Rotation {
	s, c := math.Sincos(float64(pos) * math.Pow(theta, -float64(i)/float64(n)))
	return vision.Rotation{Cos: float32(c), Sin: float32(s)}
}

// Pack text projections together but restart RoPE and the causal mask for
// each caption. A supplied EOS ends the part that can affect the pooled row.
func (m *Model) captions(ctx context.Context, device vision.Device, inputs []model.EmbeddingInput, result *model.EmbedResult) error {
	const batch = 2048
	t := m.text
	c := m.cfg
	var ids []int
	flush := func() error {
		if len(ids) == 0 {
			return nil
		}
		x, err := m.embedding.ReadRows(ids)
		if err != nil {
			return err
		}
		if err := t.Encode(ctx, x, device, &m.Weights); err != nil {
			return err
		}
		for _, span := range t.Frames {
			row := x[(span[1]-1)*c.Text:][:c.Text]
			if err := m.norm(row, m.textNorm, c.TextEps); err != nil {
				return err
			}
			if err := m.project(row, m.textProject, result); err != nil {
				return err
			}
		}
		result.InputTokens += len(ids)
		t.Frames, t.Rotations, ids = nil, nil, nil
		return nil
	}
	for _, in := range inputs {
		if err := ctx.Err(); err != nil {
			return err
		}
		tokens := m.tok.EncodeAdded(in.Text)
		if i := slices.Index(tokens, c.EOS); i >= 0 {
			tokens = tokens[:i]
		}
		if m.Limit > 0 && len(tokens) > m.Limit-2 {
			tokens = tokens[:m.Limit-2]
		}
		if len(ids)+len(tokens)+2 > batch {
			if err := flush(); err != nil {
				return err
			}
		}
		start := len(ids)
		ids = append(ids, m.tok.Added["<s>"])
		ids = append(ids, tokens...)
		ids = append(ids, c.EOS)
		t.Frames = append(t.Frames, [2]int{start, len(ids)})
		half := c.TextHead / 2
		for pos := range len(ids) - start {
			for j := range half {
				t.Rotations = append(t.Rotations, rotation(pos, j, half, c.TextTheta))
			}
		}
	}
	return flush()
}

// The video transformer rotates split halves, with independent frequency
// ranges for time, height and width. Time gets the remaining pair(s).
func (m *Model) video(ctx context.Context, device vision.Device, x []float32, frames, h, w int) error {
	t := m.temporal
	n := frames * h * w
	half := m.cfg.Vision / t.Heads / 2
	side := half / 3
	t.Frames = [][2]int{{0, n}}
	t.Rotations = make([]vision.Rotation, 0, n*half)
	for i := range n {
		for axis, p := range [...]int{i / (h * w), i / w % h, i % w} {
			count := side
			if axis == 0 {
				count = half - 2*side
			}
			for j := range count {
				t.Rotations = append(t.Rotations, rotation(p, j, count, m.cfg.TimeTheta))
			}
		}
	}
	if err := t.Encode(ctx, x, device, &m.Weights); err != nil {
		return err
	}
	return m.norm(x, m.temporalNorm, t.Epsilon)
}

// Scale the longest edge, then round each side up to a full 2x2 patch group.
func (m *Model) frame(src image.Image, size int) (vision.Frame, error) {
	if src == nil || src.Bounds().Empty() {
		return vision.Frame{}, invalid("expected a nonempty image")
	}
	w, h := src.Bounds().Dx(), src.Bounds().Dy()
	if w <= 0 || h <= 0 || w > 32768 || h > 32768 || w*h > 64<<20 {
		return vision.Frame{}, invalid("image dimensions %dx%d exceed limit", w, h)
	}
	scale := float64(size) / float64(max(w, h))
	grid := m.cfg.Patch * m.cfg.Merge
	units := func(n int) int { return (max(1, int(math.RoundToEven(float64(n)*scale))) + grid - 1) / grid }
	return vision.Frame{A: src, Width: units(w), Height: units(h)}, nil
}

// A video shares the image tower but has a single temporal pool and limit.
// Stills can have different aspect ratios, each with its own attention span.
func (m *Model) media(ctx context.Context, device vision.Device, frames []vision.Frame, video bool, result *model.EmbedResult) error {
	encoded, err := m.visual.EncodeWithDevice(ctx, frames, device)
	if err != nil {
		return err
	}
	if video {
		x := slices.Concat(encoded...)
		if err := m.video(ctx, device, x, len(frames), frames[0].Height, frames[0].Width); err != nil {
			return err
		}
		encoded = [][]float32{x}
	}
	h := m.cfg.Vision
	pooled := make([]float32, 0, len(encoded)*h)
	for _, x := range encoded {
		if err := m.norm(x, m.visualNorm, m.cfg.VisionEps); err != nil {
			return err
		}
		result.InputTokens += len(x) / h
		row := x[:h]
		for x = x[h:]; len(x) > 0; x = x[h:] {
			for j, v := range x[:h] {
				row[j] = max(row[j], v)
			}
		}
		pooled = append(pooled, row...)
	}
	return m.project(pooled, m.visualProject, result)
}

func (m *Model) videoFrames(images []image.Image) ([]vision.Frame, error) {
	if len(images) < 1 || len(images) > 600 {
		return nil, invalid("provide 1 to 600 video frames")
	}
	frames := make([]vision.Frame, len(images))
	for i, src := range images {
		f, err := m.frame(src, m.videoSize)
		if err != nil {
			return nil, err
		}
		if src.Bounds().Size() != images[0].Bounds().Size() {
			return nil, invalid("video frame sizes differ")
		}
		frames[i] = f
	}
	if err := m.checkLimit(len(frames) * frames[0].Height * frames[0].Width); err != nil {
		return nil, err
	}
	return frames, nil
}

func (m *Model) checkLimit(n int) error {
	if m.Limit > 0 && n > m.Limit {
		return invalid("media requires %d tokens, context limit is %d", n, m.Limit)
	}
	return nil
}

func (m *Model) Embed(ctx context.Context, req model.EmbedRequest) (model.EmbedResult, error) {
	var result model.EmbedResult
	if len(req.Inputs) == 0 || req.Dimensions != 0 && req.Dimensions != m.Dimensions {
		return result, invalid("Clipstral requires inputs and %d dimensions", m.Dimensions)
	}
	if req.Task != "" || req.PromptName != "" {
		return result, invalid("Clipstral does not use task adapters or prompt names")
	}
	for i, in := range req.Inputs {
		if in.Audio != nil || in.Parts != nil || in.Image != nil && in.Video != nil || in.Text != "" && (in.Image != nil || in.Video != nil) ||
			!utf8.ValidString(in.Text) || in.FPS != 0 && (in.Video == nil || in.FPS < 0 || math.IsNaN(in.FPS) || math.IsInf(in.FPS, 0)) {
			return result, invalid("input %d: provide one UTF-8 text, image or video per Clipstral vector", i)
		}
	}
	m.Device.SetContext(ctx)
	defer m.Device.SetContext(context.Background())
	defer m.Weights.ReleaseScratch()
	// The CPU uses the Go tower and shared float cache. Native devices can
	// retain all the hidden rows on the device between layers.
	device, _ := m.Device.(vision.Device)
	for i := 0; i < len(req.Inputs); {
		if err := ctx.Err(); err != nil {
			return model.EmbedResult{}, err
		}
		start := i
		for i < len(req.Inputs) && req.Inputs[i].Image == nil && req.Inputs[i].Video == nil {
			i++
		}
		if i > start {
			if err := m.captions(ctx, device, req.Inputs[start:i], &result); err != nil {
				return model.EmbedResult{}, err
			}
			continue
		}
		var frames []vision.Frame
		video := req.Inputs[i].Video
		if video != nil {
			var err error
			frames, err = m.videoFrames(video)
			if err != nil {
				return model.EmbedResult{}, fmt.Errorf("input %d: %w", i, err)
			}
			i++
		} else {
			tokens := 0
			for i < len(req.Inputs) && req.Inputs[i].Image != nil {
				f, err := m.frame(req.Inputs[i].Image, m.imageSize)
				if err != nil {
					return model.EmbedResult{}, fmt.Errorf("input %d: %w", i, err)
				}
				n := f.Width * f.Height
				if tokens > 0 && tokens+n > vision.EmbeddingBatchTokens {
					break
				}
				if err := m.checkLimit(n); err != nil {
					return model.EmbedResult{}, fmt.Errorf("input %d: %w", i, err)
				}
				frames = append(frames, f)
				tokens += n
				i++
			}
		}
		if err := m.media(ctx, device, frames, video != nil, &result); err != nil {
			return model.EmbedResult{}, fmt.Errorf("input %d: %w", start, err)
		}
	}
	return result, nil
}

package jina

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/vision"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

// Omni samples up to 32 evenly spaced frames, rounding down.
func (*Model) VideoFrameIndices(total int) []int {
	return vision.FrameIndices(total, min(total, 32), false)
}

// Keep frames separate until we know which inputs fit in one text batch.
// Each offset points at the first visual placeholder in that input.
type visualRows struct {
	frames  []vision.Frame
	offsets []int
}

func (r *run) embedInput(prefix string, in model.EmbeddingInput, images *visualRows) ([]float32, error) {
	parts := in.Parts
	if parts == nil {
		parts = []model.EmbeddingInput{in}
	} else if len(parts) == 0 || in.Text != "" || in.Image != nil || in.Video != nil || in.Audio != nil || in.FPS != 0 {
		return nil, invalid("provide either one input or nonempty parts")
	}
	hasMedia := false
	for _, p := range parts {
		if p.Parts != nil {
			return nil, invalid("embedding parts cannot be nested")
		}
		if p.Video == nil && p.FPS != 0 {
			return nil, invalid("FPS requires video frames")
		}
		hasMedia = hasMedia || p.Image != nil || p.Video != nil || p.Audio != nil
	}
	var text strings.Builder
	if !hasMedia {
		text.WriteString(prefix)
		for _, p := range parts {
			text.WriteString(p.Text)
		}
		ids := r.formatted(text.String())
		return r.tokens(ids[:min(len(ids), r.Limit)])
	}
	cfg := r.cfg
	ids := []int{r.tok.Added["<|im_start|>"]}
	text.WriteString("user\n")
	text.WriteString(prefix)
	type clip struct {
		offset  int
		samples []float32
	}
	var clips []clip
	flush := func() {
		ids = append(ids, r.tok.Encode(text.String())...)
		text.Reset()
	}
	media := func(start, token, end, n int) int {
		flush()
		ids = append(ids, start)
		at := len(ids)
		for range n {
			ids = append(ids, token)
		}
		ids = append(ids, end)
		return at
	}
	visual := func(f vision.Frame, id int) {
		images.frames = append(images.frames, f)
		images.offsets = append(images.offsets, media(cfg.VisionStart, id, cfg.VisionEnd, f.Width*f.Height))
	}
	for _, in := range parts {
		text.WriteString(in.Text)
		if in.Image != nil {
			f, err := r.task.vision.Frame(in.Image, in.Image, false)
			if err != nil {
				return nil, invalid("%v", err)
			}
			visual(f, cfg.ImageToken)
		}
		if in.Video != nil {
			fps, n := in.FPS, len(in.Video)
			if fps == 0 {
				// Qwen3VLProcessor assumes 24 fps for pre-sampled arrays
				// without metadata, including the file processor's frames.
				fps = 24
			}
			if n < 1 || n > 600 || fps <= 0 || math.IsNaN(fps) || math.IsInf(fps, 0) {
				return nil, invalid("provide 1 to 600 video frames and positive FPS")
			}
			// Frame arrays are already sampled. The file decoder applies
			// the 32-frame limit before passing a clip to the engine.
			for i := 0; i < n; i += 2 {
				j := min(i+1, n-1)
				f, err := r.task.vision.VideoFrame(in.Video[i], in.Video[j], n)
				if err != nil {
					return nil, invalid("%v", err)
				}
				if in.Video[i].Bounds().Size() != in.Video[0].Bounds().Size() {
					return nil, invalid("video frame sizes differ")
				}
				fmt.Fprintf(&text, "<%.1f seconds>", (float64(i)/fps+float64(j)/fps)/2)
				visual(f, cfg.VideoToken)
			}
		}
		if in.Audio != nil {
			n := (audio.Frames(len(in.Audio)) + 1) / 2 / 2
			if n < 1 || len(in.Audio) > audio.WindowSamples {
				return nil, invalid("audio must have 321 to %d samples at 16 kHz", audio.WindowSamples)
			}
			for _, v := range in.Audio {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					return nil, invalid("non-finite audio sample")
				}
			}
			clips = append(clips, clip{media(cfg.AudioStart, cfg.AudioToken, cfg.AudioEnd, n), in.Audio})
		}
		if len(ids) > r.Limit {
			return nil, invalid("media prompt exceeds context limit of %d tokens", r.Limit)
		}
	}
	flush()
	ids = append(ids, r.tok.Added["<|im_end|>"])
	ids = append(ids, r.tok.Encode("\n")...)
	if len(ids) > r.Limit {
		return nil, invalid("media prompt has %d tokens, context limit is %d", len(ids), r.Limit)
	}
	x, err := r.tokens(ids)
	if err != nil {
		return nil, err
	}
	for _, c := range clips {
		v, err := r.encodeAudio(c.samples)
		if err != nil {
			return nil, err
		}
		copy(x[c.offset*r.Hidden:], v)
	}
	return x, nil
}

func (m *Model) Embed(ctx context.Context, req model.EmbedRequest) (model.EmbedResult, error) {
	var result model.EmbedResult
	if req.Task == "" {
		req.Task = "retrieval"
	}
	t := m.tasks[req.Task]
	if t == nil {
		return result, invalid("unknown embedding task %q", req.Task)
	}
	prefix := "Document: "
	switch req.PromptName {
	case "query":
		prefix = "Query: "
	case "", "document":
	default:
		return result, invalid("prompt name must be query or document")
	}
	d := req.Dimensions
	if d == 0 {
		d = m.Hidden
	}
	if d < 1 || d > m.Hidden || len(req.Inputs) == 0 {
		return result, invalid("provide inputs and 1 to %d dimensions", m.Hidden)
	}
	r, err := m.start(ctx)
	if err != nil {
		return result, err
	}
	defer r.finish()
	r.task = t
	var batch []float32
	var lengths []int
	var images visualRows
	flush := func() error {
		if len(batch) == 0 {
			return nil
		}
		values, err := t.vision.EncodeWithDevice(ctx, images.frames, r)
		if err != nil {
			return err
		}
		for i, v := range values {
			copy(batch[images.offsets[i]*m.Hidden:], v)
		}
		images = visualRows{}
		if err := r.forward(batch, lengths); err != nil {
			return err
		}
		end := 0
		for _, n := range lengths {
			end += n * m.Hidden
			// Matryoshka truncation precedes L2 normalization.
			row := slices.Clone(batch[end-m.Hidden:][:d])
			var ss float64
			for _, v := range row {
				ss += float64(v) * float64(v)
			}
			if math.IsNaN(ss) || math.IsInf(ss, 0) {
				return fmt.Errorf("non-finite embedding")
			}
			scale := float32(1 / max(1e-12, math.Sqrt(ss)))
			for i := range row {
				row[i] *= scale
			}
			result.Embeddings = append(result.Embeddings, row)
			result.InputTokens += n
		}
		batch, lengths = nil, nil
		return nil
	}
	for i, input := range req.Inputs {
		if err := ctx.Err(); err != nil {
			return model.EmbedResult{}, err
		}
		var rows visualRows
		x, err := r.embedInput(prefix, input, &rows)
		if err != nil {
			return model.EmbedResult{}, fmt.Errorf("input %d: %w", i, err)
		}
		if len(batch)+len(x) > batchSize*m.Hidden {
			if err := flush(); err != nil {
				return model.EmbedResult{}, err
			}
		}
		images.frames = append(images.frames, rows.frames...)
		for _, offset := range rows.offsets {
			images.offsets = append(images.offsets, len(batch)/m.Hidden+offset)
		}
		if batch == nil {
			batch = x
		} else {
			batch = append(batch, x...)
		}
		lengths = append(lengths, len(x)/m.Hidden)
	}
	if err := flush(); err != nil {
		return model.EmbedResult{}, err
	}
	return result, nil
}

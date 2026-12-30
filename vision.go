package engine

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"image"
	"image/draw"
	"math"

	"github.com/adrianliechti/wingman-engine/internal/vision"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

// A generative model may have a visual encoder for its media positions.
type visionEncoder interface {
	Video() bool
	Frame(a, b image.Image, video bool) (vision.Frame, error)
	EncodeWithDevice(context.Context, []vision.Frame, vision.Device) ([][]float32, error)
}

type mediaSpan struct {
	vision.Frame
	start, stride int
	pair          bool // B is a separate video frame
}
type mediaPrompt struct{ spans []mediaSpan }

// A session keeps this instead of the caller's images or their embeddings.
type mediaKey struct {
	start int
	hash  [32]byte
}

func validatePart(p Part) error {
	if p.Video != nil {
		if p.Text != "" || p.Image != nil || len(p.Video) == 0 || len(p.Video) > 600 || p.FPS < 0 || math.IsNaN(p.FPS) || math.IsInf(p.FPS, 0) {
			return errors.New("expected 1..600 sampled video frames and a valid frame rate")
		}
		return nil
	}
	if (p.Image == nil) == (p.Text == "") || p.FPS != 0 {
		return errors.New("provide exactly one text, image or video per part")
	}
	return nil
}

// Replace template slots, never token IDs discovered in user text. This
// pass also runs on cache probes, so it only needs frame dimensions.
func (e *Engine) expandMedia(template []int, parts []Part, m *mediaPrompt) ([]int, error) {
	if e.visionErr != nil {
		return nil, e.visionErr
	}
	if e.vision == nil {
		return nil, errors.New("checkpoint has no supported vision encoder")
	}
	var ids []int
	var err error
	marker := func(name string) int {
		id, ok := e.tok.SpecialToken(name)
		if !ok && err == nil {
			err = fmt.Errorf("missing vision marker %s", name)
		}
		return id
	}
	add := func(name string) { ids = append(ids, marker(name)) }
	for _, id := range template {
		if id != model.MediaMarker {
			ids = append(ids, id)
			continue
		}
		if len(parts) == 0 {
			return nil, errors.New("unexpected media marker")
		}
		part := parts[0]
		parts = parts[1:]
		video := part.Video != nil
		frames := part.Video
		fps := part.FPS
		if fps == 0 {
			fps = 2
		}
		if video {
			if !e.vision.Video() {
				return nil, fmt.Errorf("%s does not support video", e.cfg.Type)
			}
			if e.cfg.Q4 != nil {
				add("<|vision_start|>")
			} else if e.cfg.Muse != nil {
				add("<|vid_start|>")
			}
		} else {
			frames = []image.Image{part.Image}
		}
		temporal, count := 2, len(frames)
		if e.cfg.Gemma != nil {
			temporal = 1
			count = min(count, 32)
		}
		for index := 0; index < count; index += temporal {
			// Gemma samples up to 32 uniformly spaced frames. Retain
			// their original indexes for the mm:ss prompt timestamps.
			i := index * len(frames) / count
			j := min(i+temporal-1, len(frames)-1)
			f, problem := e.vision.Frame(frames[i], frames[j], video)
			if problem != nil {
				return nil, problem
			}
			if frames[i].Bounds().Size() != frames[0].Bounds().Size() {
				return nil, errors.New("video frames must have equal dimensions")
			}
			var token int
			stride := f.Width
			switch {
			case e.cfg.Gemma != nil:
				if video {
					seconds := int(float64(i) / fps)
					stamp := fmt.Sprintf("%02d:%02d ", seconds/60, seconds%60)
					if i > 0 {
						stamp = " " + stamp
					}
					ids = append(ids, e.tok.Encode(stamp)...)
					token = marker("<|video|>")
				} else {
					token = marker("<|image|>")
				}
				add("<|image>")
			case e.cfg.Q4 != nil:
				if video {
					ids = append(ids, e.tok.Encode(fmt.Sprintf("<%.1f seconds>", float64(i+j)/(2*fps)))...)
					token = marker("<|video_pad|>")
				} else {
					token = marker("<|image_pad|>")
				}
				add("<|vision_start|>")
			case e.cfg.Muse != nil:
				if video {
					if i != 0 {
						add("<|vid_frame_separator|>")
					}
					ids = append(ids, e.tok.Encode(fmt.Sprintf("Time: %.1fs", float64(i)/fps))...)
					token = marker("<|video|>")
				} else {
					add("<|image_start|>")
					token = marker("<|patch|>")
				}
			case e.cfg.M5 != nil:
				token = marker("[IMG]")
				stride++
			case e.cfg.Ink != nil:
				token = marker("<|unused_200054|>")
			}
			if len(ids)+stride*f.Height >= e.limit {
				return nil, fmt.Errorf("media exceeds context limit of %d tokens", e.limit)
			}
			if m != nil {
				m.spans = append(m.spans, mediaSpan{f, len(ids), stride, i != j})
			}
			for row := range f.Height {
				for range f.Width {
					ids = append(ids, token)
				}
				if e.cfg.M5 != nil {
					if row+1 == f.Height {
						add("[IMG_END]")
					} else {
						add("[IMG_BREAK]")
					}
				}
			}
			if e.cfg.Q4 != nil {
				add("<|vision_end|>")
			} else if e.cfg.Gemma != nil {
				add("<image|>")
			}
			if err != nil {
				return nil, err
			}
		}
		if video {
			if e.cfg.Q4 != nil {
				add("<|vision_end|>")
			} else if e.cfg.Muse != nil {
				add("<|vid_end|>")
			}
		} else if e.cfg.Muse != nil {
			add("<|image_end|>")
		}
	}
	if len(parts) > 0 {
		return nil, errors.New("unrendered media")
	}
	return ids, err
}

// The same placeholder IDs can represent unrelated images. Hash each one
// separately so that a new image keeps the history before it.
func (m mediaPrompt) keys(ctx context.Context) ([]mediaKey, error) {
	var keys []mediaKey
	for _, s := range m.spans {
		h := sha256.New()
		b := s.A.Bounds()
		fmt.Fprintf(h, "%d/%d/%d/%d/", s.Width, s.Height, b.Dx(), b.Dy())
		row := image.NewRGBA(image.Rect(0, 0, b.Dx(), 1))
		sources := []image.Image{s.A}
		if s.pair {
			sources = append(sources, s.B)
		}
		for _, src := range sources {
			for y := range b.Dy() {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
				// Match the RGB conversion in the encoder, including alpha.
				draw.Draw(row, row.Bounds(), image.White, image.Point{}, draw.Src)
				draw.Draw(row, row.Bounds(), src, src.Bounds().Min.Add(image.Pt(0, y)), draw.Over)
				h.Write(row.Pix)
			}
		}
		key := mediaKey{start: s.start}
		h.Sum(key.hash[:0])
		keys = append(keys, key)
	}
	return keys, nil
}

// Qwen interleaves temporal, height and width rotary pairs. Text resumes
// after the larger grid dimension. KV addresses remain ordinary token offsets.
func (m mediaPrompt) positions(limit int) [][3]uint32 {
	pos := make([][3]uint32, limit)
	i, base := 0, 0
	text := func(end int) {
		for i < end {
			v := uint32(base)
			pos[i] = [3]uint32{v, v, v}
			i++
			base++
		}
	}
	for _, s := range m.spans {
		text(s.start)
		for y := range s.Height {
			for x := range s.Width {
				pos[i] = [3]uint32{uint32(base), uint32(base + y), uint32(base + x)}
				i++
			}
		}
		base += max(s.Width, s.Height)
	}
	text(limit)
	return pos
}

func (e *Engine) bindMedia(ctx context.Context, m mediaPrompt, shared int) (func(), error) {
	var frames []vision.Frame
	var spans []mediaSpan
	for _, s := range m.spans {
		if s.start+s.stride*s.Height > shared {
			frames = append(frames, s.Frame)
			spans = append(spans, s)
		}
	}
	var device vision.Device
	if gpu, ok := e.run.(interface {
		VisionDevice(context.Context) vision.Device
	}); ok && len(frames) > 0 {
		device = gpu.VisionDevice(ctx)
		defer device.Close()
	}
	embeddings, err := e.vision.EncodeWithDevice(ctx, frames, device)
	if err != nil {
		return nil, err
	}
	rows := make(map[int][]float32)
	var positions [][3]uint32
	for i, s := range spans {
		data := embeddings[i]
		for y := range s.Height {
			for x := range s.Width {
				rows[s.start+y*s.stride+x] = data[:e.cfg.Hidden]
				data = data[e.cfg.Hidden:]
			}
		}
	}
	if e.cfg.Q4 != nil {
		positions = m.positions(e.limit)
	}
	run, ok := e.run.(interface {
		BindMedia(map[int][]float32, [][3]uint32) (func(), error)
	})
	if !ok {
		return nil, errors.New("backend does not support vision")
	}
	return run.BindMedia(rows, positions)
}

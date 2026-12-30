package engine

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/clipstral"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/jina"
	"github.com/adrianliechti/wingman-engine/internal/qwenimage"
	"github.com/adrianliechti/wingman-engine/internal/vision"
	"github.com/adrianliechti/wingman-engine/internal/voxtral"
	"github.com/adrianliechti/wingman-engine/internal/whisper"
	"github.com/adrianliechti/wingman-engine/pkg/model/gemma"
	"github.com/adrianliechti/wingman-engine/pkg/model/inkling"
	"github.com/adrianliechti/wingman-engine/pkg/model/mistral"
	"github.com/adrianliechti/wingman-engine/pkg/model/muse"
	"github.com/adrianliechti/wingman-engine/pkg/model/qwen"
)

type config struct {
	graph.Config
	Gemma        *gemma.Config     `json:"-"`
	Jina         string            `json:"-"`
	Temperatures jina.Temperatures `json:"-"`
	Vision       json.RawMessage   `json:"vision_config"`
	Ink          *inkling.Config   `json:"-"`
	M5           *mistral.Config   `json:"-"`
	Muse         *muse.Config      `json:"-"`
	Q4           *qwen.Config      `json:"-"`
}

// ErrImageModel is returned by Open for diffusion snapshots.
var ErrImageModel = errors.New("image generation snapshot: use GenerateImage or wingman image")

func (c *config) audio() bool {
	return c.Type == voxtral.TTS || c.Type == whisper.Architecture || c.Type == voxtral.Realtime
}

func (c *config) encoder() bool {
	return c.Jina == jina.Omni || c.Jina == jina.Ranking || c.Type == clipstral.Architecture
}

func (c config) modelOpt() bool {
	return c.Q4 != nil && c.Q4.NVFP4 || c.Gemma != nil && c.Gemma.NVFP4
}

func readConfig(dir string) (config, error) {
	var c config
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if os.IsNotExist(err) {
		if data, e := os.ReadFile(filepath.Join(dir, "params.json")); e == nil {
			var header struct {
				Type string `json:"model_type"`
			}
			if err = json.Unmarshal(data, &header); err != nil {
				return c, err
			}
			if header.Type == voxtral.TTS {
				c.Type = header.Type
				return c, nil
			}
			c.Config, c.M5, err = mistral.Parse(data)
			if c.M5 != nil {
				c.Vision = c.M5.Vision
			}
			return c, err
		}
		if _, e := os.Stat(filepath.Join(dir, "model_index.json")); e == nil {
			return c, ErrImageModel
		}
	}
	if err != nil {
		return c, err
	}
	// Some conditional models use an array of EOS ids at the top level.
	// Identify them before decoding the scalar text configuration.
	var header struct {
		Type          string          `json:"model_type"`
		Architectures []string        `json:"architectures"`
		Vision        json.RawMessage `json:"vision_config"`
	}
	if err = json.Unmarshal(raw, &header); err != nil {
		return c, err
	}
	if header.Type == whisper.Architecture || header.Type == voxtral.Realtime || header.Type == clipstral.Architecture {
		c.Type = header.Type
		return c, nil
	}
	if len(header.Architectures) == 1 {
		switch arch := header.Architectures[0]; arch {
		case jina.Omni, jina.Ranking:
			c.Jina, c.Type = arch, arch
			return c, nil
		case jina.Decision:
			c.Jina = arch
		}
	}
	if header.Type == "gemma4" {
		c.Config, c.Gemma, err = gemma.Parse(raw)
		if err != nil {
			return c, err
		}
		if c.Jina == jina.Decision {
			if c.Gemma.NVFP4 {
				return c, errors.New("Jina Decision requires a floating point Gemma backbone")
			}
			c.Gemma.Markers = jina.MarkerCount
			c.Temperatures, err = jina.LoadTemperatures(dir)
		} else {
			c.Vision = header.Vision
		}
		return c, err
	}
	if c.Jina != "" {
		return c, fmt.Errorf("expected a Gemma 4 decision backbone")
	}
	if err = json.Unmarshal(raw, &c); err != nil {
		return c, err
	}
	if c.Type == "inkling2_loop" {
		c.Config, c.Ink, err = inkling.Parse(raw)
		return c, err
	}
	if c.Type == "muse_glimmer" {
		c.Config, c.Muse, err = muse.Parse(raw)
		return c, err
	}
	if c.Type == "qwen4_moe" {
		var nested struct {
			Text         json.RawMessage      `json:"text_config"`
			Quantization *checkpoint.ModelOpt `json:"quantization_config"`
		}
		if err = json.Unmarshal(raw, &nested); err != nil {
			return c, err
		}
		var q qwen.Config
		if err = json.Unmarshal(nested.Text, &q); err != nil {
			return c, fmt.Errorf("qwen4_moe text_config: %w", err)
		}
		c.Quantization = nil // validate the root recipe separately from text_config
		if err = json.Unmarshal(nested.Text, &c); err != nil {
			return c, err
		}
		if nested.Quantization != nil {
			if len(q.PLE) != 1 || !nested.Quantization.QwenNVFP4(c.Layers, q.PLE[0]-1) {
				return c, errors.New("expected Qwen4 ModelOpt NVFP4 experts and the FP8 lexical table")
			}
			q.NVFP4 = true
		}
		c.Type, c.Q4, c.Intermediate, c.Theta = "qwen4_moe", &q, q.ExpertWidth, q.Rope.Theta
	}
	if c.Dim == 0 && c.Heads > 0 {
		c.Dim = c.Hidden / c.Heads
	}
	return c, nil
}

func (c config) validate() error {
	if c.Gemma != nil {
		if err := c.Gemma.Validate(c.Config); err != nil {
			return err
		}
	} else if c.Ink != nil {
		if err := c.Ink.Validate(c.Config); err != nil {
			return err
		}
	} else if c.M5 != nil {
		if err := c.M5.Validate(c.Config); err != nil {
			return err
		}
	} else if c.Q4 != nil {
		if err := c.Q4.Validate(c.Config); err != nil {
			return err
		}
		if c.Sliding || c.Scaling != nil || c.Quantization != nil || (c.Activation != "" && c.Activation != "silu") {
			return errors.New("expected Qwen4 SiLU, default RoPE and a supported weight layout")
		}
	} else if c.Muse != nil {
		if err := c.Muse.Validate(c.Config); err != nil {
			return err
		}
	} else if c.Type == "muse_glimmer" {
		return errors.New("muse_glimmer requires packed fractional_q4 INT4 or ModelOpt NVFP4 weights")
	} else {
		return fmt.Errorf("unsupported architecture %q (expected Voxtral Realtime, Voxtral TTS, Whisper large-v3-turbo, Gemma 4, Jina, mistral_contrastive, qwen4_moe, muse_glimmer, inkling2_loop or mistral5_nano)", c.Type)
	}
	if c.Hidden <= 0 || c.Hidden > 65536 || c.Intermediate <= 0 || c.Intermediate > 262144 ||
		c.Heads <= 0 || c.Heads > 512 || c.KVHeads <= 0 || c.Heads%c.KVHeads != 0 ||
		c.Dim <= 0 || c.Dim%2 != 0 || c.Dim > 1024 || c.Layers <= 0 || c.Layers > 512 ||
		c.Vocab <= 0 || c.Vocab > 1<<20 || c.MaxLen <= 0 || c.Epsilon <= 0 || c.Ink == nil && c.Theta <= 0 || c.EOS < 0 || c.EOS >= c.Vocab {
		return errors.New("invalid model dimensions or parameters")
	}
	return nil
}

// Report describes a local snapshot without allocating weights. Estimates
// cover eligible matrices only and exclude activations and device overhead.
type Report struct {
	Package                                                  *PackageInfo `json:",omitempty"`
	StoredWeightBytes                                        int64        `json:",omitempty"`
	ModelOptNVFP4                                            bool         `json:",omitempty"`
	SpeechGeneration, Transcription, StreamingTranscription  bool         `json:",omitempty"`
	SampleRate                                               int          `json:",omitempty"`
	Embeddings, Reranking, Decisions, Audio                  bool         `json:",omitempty"`
	Dimensions                                               int          `json:",omitempty"`
	Tasks, Voices                                            []string     `json:",omitempty"`
	ImageGeneration                                          bool         `json:",omitempty"`
	Architecture                                             string
	Image, Video                                             bool
	VisionReason                                             string `json:",omitempty"`
	KVBytesAt4096, KVBytesAt4096Int8, KVBytesAt4096Int4      int64
	Supported                                                bool
	Reason                                                   string `json:",omitempty"`
	Shards, Tensors                                          int
	DiskEmbeddingBytes                                       int64 `json:",omitempty"`
	ContextLimit                                             int   `json:",omitempty"`
	SourceBytes, WeightBytes4, WeightBytes8, KVBytesPerToken int64
	WeightBytesSourceExperts4                                int64 `json:",omitempty"`
	WeightBytes4ExpertGroup64                                int64 `json:",omitempty"`
	WeightBytes8Experts4                                     int64 `json:",omitempty"`
}

// Inspect reads the headers of a local snapshot by name or explicit path.
func Inspect(dir string) (Report, error) {
	dir, err := ModelPath(dir)
	if err != nil {
		return Report{}, err
	}
	c, err := readConfig(dir)
	if errors.Is(err, ErrImageModel) {
		m, err := qwenimage.Open(dir)
		if err != nil {
			return Report{}, err
		}
		return Report{
			Architecture: qwenimage.Architecture, Supported: true, ImageGeneration: true,
			SourceBytes: m.SourceBytes, Shards: m.Shards, Tensors: m.Tensors,
		}, nil
	}
	if err != nil {
		return Report{}, err
	}
	if c.encoder() {
		return inspectEncoder(dir, c.Type)
	}
	if c.audio() {
		return inspectAudio(dir, c.Type), nil
	}
	s, err := checkpoint.Open(dir)
	if err != nil {
		return Report{}, err
	}
	r := Report{Architecture: c.Type, Shards: s.Shards, Tensors: len(s.Tensors), SourceBytes: s.Size, WeightBytes4: s.Bytes(4), WeightBytes8: s.Bytes(8)}
	if err = c.validate(); err == nil {
		var plan *graph.Program
		plan, err = planModel(c, s, c.MaxLen)
		if err == nil {
			err = validateAssignments(plan, s)
		}
		if err == nil {
			r.Package, r.ModelOptNVFP4 = s.Package, c.modelOpt()
			report(plan, &r)
			r.Supported = true
			r.ContextLimit = c.MaxLen
			if c.Jina == jina.Decision {
				r.Architecture, r.Decisions = jina.Decision, true
				return r, nil
			}
			encoder, problem := vision.New(c.Type, c.Hidden, c.Vision, s)
			r.Image, r.Video = encoder != nil, encoder.Video()
			if problem != nil {
				r.VisionReason = problem.Error()
			}
			return r, nil
		}
	}
	r.Reason = err.Error()
	return r, nil
}

func planModel(c config, s *checkpoint.Snapshot, limit int) (*graph.Program, error) {
	if c.Gemma != nil {
		return c.Gemma.Plan(c.Config, s, limit)
	}
	if c.Ink != nil {
		return c.Ink.Plan(c.Config, s, limit)
	}
	if c.Muse != nil {
		return c.Muse.Plan(c.Config, s, limit)
	}
	if c.M5 != nil {
		return c.M5.Plan(c.Config, s, limit)
	}
	return c.Q4.Plan(c.Config, s, limit)
}
func report(p *graph.Program, r *Report) {
	hasExperts := false
	for _, b := range p.Buffers {
		if b.Expert {
			hasExperts = true
			break
		}
	}
	r.WeightBytes4, r.WeightBytes8 = 0, 0
	bits4 := 4
	if p.Config.Type == "mistral5_nano" {
		bits4 = 0 // the native MXFP4 checkpoint keeps BF16 dense layers
	}
	for _, b := range p.Buffers {
		if b.Name == "" {
			continue
		}
		size := func(bits, expertBits int) int64 {
			if b.Packed != nil {
				return int64(b.Packed.Size())
			}
			if b.Vector {
				return int64(b.N) * 4
			}
			return b.Tensor.Bytes(b.Bits(bits, expertBits))
		}
		if r.Package != nil || r.ModelOptNVFP4 {
			r.StoredWeightBytes += size(0, 0)
			continue
		}
		r.WeightBytes4 += size(bits4, 0)
		r.WeightBytes8 += size(8, 0)
		if p.Config.Type == "qwen4_moe" || p.Config.Type == "gemma4" && hasExperts {
			if b.Expert {
				expert := b.Tensor
				expert.Q4Group64 = true
				r.WeightBytes4ExpertGroup64 += expert.Bytes(b.Bits(4, 0))
			} else {
				r.WeightBytes4ExpertGroup64 += size(4, 0)
			}
			r.WeightBytesSourceExperts4 += size(0, 4)
			r.WeightBytes8Experts4 += size(8, 4)
		}
	}
	if p.Table != nil {
		r.DiskEmbeddingBytes = p.Table.Bytes()
	}
	if p.Config.Type == "muse_glimmer" || p.Config.Type == "inkling2_loop" {
		r.WeightBytes8 = 0
	}
	r.KVBytesPerToken = p.KVBytesPerToken
	tokens := min(p.Config.MaxLen, 4096)
	r.KVBytesAt4096 = int64(tokens)*r.KVBytesPerToken - int64(max(0, tokens-p.Slots))*p.WindowBytesPerToken

	// The indexer and recurrent state retain their original precision.
	var groups int64
	for _, op := range p.Steps {
		if op.Kind != "score" && op.Kind != "mix" {
			continue
		}
		if op.Stride%32 != 0 {
			return
		}
		slots := tokens
		if op.Slots != 0 {
			slots = min(tokens, op.Slots)
		}
		groups += int64(slots) * int64(op.Stride/32)
	}
	r.KVBytesAt4096Int8 = r.KVBytesAt4096 - groups*(32-9)*4
	r.KVBytesAt4096Int4 = r.KVBytesAt4096 - groups*(32-5)*4
}

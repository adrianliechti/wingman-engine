package voxtral

import (
	"context"
	"fmt"
	"math"
	"path/filepath"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/kernels/activation"
	"github.com/adrianliechti/wingman-engine/internal/tokenizer"
)

const (
	tokenMS         = 80
	samplesPerToken = audio.SampleRate * tokenMS / 1000
	leftPad         = 32
	lookAhead       = 40 // 400-sample centered window, hop 160
	overlap         = 200 + lookAhead
	block           = 64 // audio tokens per offline batch
	streamPad       = 32
	streamWord      = 33
)

type hfConfig struct {
	graph.Config
	Window  int `json:"sliding_window"`
	BOS     int `json:"bos_token_id"`
	MelBins int `json:"num_mel_bins"`
	Rope    struct {
		Theta float64 `json:"rope_theta"`
		Type  string  `json:"rope_type"`
	} `json:"rope_parameters"`
}

func (c *hfConfig) valid() bool {
	c.Theta = c.Rope.Theta
	return c.Rope.Type == "default" && c.Activation == "silu" && c.Window > 0 && c.Window <= 8192 && validTransformer(c.Config)
}

type Transcriber struct {
	audio.Base
	Limit                  int
	tok                    *tokenizer.BPE
	delayMS, activeDelay   int
	audio, text            transformer
	tokens                 checkpoint.Tensor
	conv1, conv2, up, down audio.Projection
}

func validDelay(ms int) bool {
	return ms == 2400 || ms >= tokenMS && ms <= 1200 && ms%tokenMS == 0
}

// OpenRealtime validates the Transformers export, including both halves
// of the streaming processor, before constructing either executor.
func OpenRealtime(dir string) (*Transcriber, error) {
	var c struct {
		Type       string   `json:"model_type"`
		Audio      hfConfig `json:"audio_config"`
		Text       hfConfig `json:"text_config"`
		Downsample int      `json:"downsample_factor"`
		Length     int      `json:"audio_length_per_tok"`
		Activation string   `json:"projector_hidden_act"`
	}
	if err := readConfig(dir, "config.json", &c); err != nil {
		return nil, err
	}
	a, t := c.Audio, c.Text
	if c.Type != Realtime || c.Downsample != 4 || c.Length != 8 || c.Activation != "gelu" ||
		!a.valid() || !t.valid() || a.Type != encoder || a.MelBins != audio.MelBins || t.Type != "voxtral_realtime_text" ||
		!t.Tied || t.BOS != 1 || t.EOS != 2 || t.Vocab < 512 || t.Vocab > 1<<20 || t.MaxLen < block || t.MaxLen > 131072 {
		return nil, fmt.Errorf("unsupported Voxtral Realtime configuration")
	}
	var p struct {
		Extractor struct {
			Rate   int     `json:"sampling_rate"`
			Hop    int     `json:"hop_length"`
			Window int     `json:"win_length"`
			FFT    int     `json:"n_fft"`
			Mel    int     `json:"feature_size"`
			Peak   float64 `json:"global_log_mel_max"`
		} `json:"feature_extractor"`
	}
	if err := readConfig(dir, "processor_config.json", &p); err != nil {
		return nil, err
	}
	f := p.Extractor
	if f.Rate != audio.SampleRate || f.Hop != 160 || f.Window != 400 || f.FFT != 400 || f.Mel != audio.MelBins || f.Peak != 1.5 {
		return nil, fmt.Errorf("unsupported Voxtral Realtime feature extractor")
	}
	var settings struct {
		Rate      int     `json:"sampling_rate"`
		FrameRate float64 `json:"frame_rate"`
		Delay     int     `json:"transcription_delay_ms"`
		LookAhead float64 `json:"streaming_look_ahead_ms"`
		LookBack  float64 `json:"streaming_look_back_ms"`
		LeftPad   int     `json:"streaming_n_left_pad_tokens"`
		Format    string  `json:"transcription_format"`
	}
	tok, err := tokenizer.LoadTekkenV7(filepath.Join(dir, "tekken.json"), t.Vocab, &settings)
	if err != nil {
		return nil, err
	}
	if tok.Added["<s>"] != 1 || tok.Added["</s>"] != 2 || tok.Added["[STREAMING_PAD]"] != streamPad || tok.Added["[STREAMING_WORD]"] != streamWord ||
		settings.Rate != audio.SampleRate || settings.FrameRate != 12.5 || settings.Format != "streaming" || settings.LeftPad != leftPad ||
		settings.LookAhead != 2.5 || settings.LookBack != 52.5 || !validDelay(settings.Delay) {
		return nil, fmt.Errorf("unsupported Voxtral streaming tokenizer")
	}
	s, err := checkpoint.Open(dir)
	if err != nil {
		return nil, err
	}
	b := &audio.Binder{Snapshot: s}
	m := &Transcriber{tok: tok, delayMS: settings.Delay, Limit: t.MaxLen}
	m.SourceBytes, m.Shards, m.Tensors = s.Size, s.Shards, len(s.Tensors)
	m.conv1 = b.Conv("audio_tower.embedder.conv1", audio.MelBins, a.Hidden, 3)
	m.conv2 = b.Conv("audio_tower.embedder.conv2", a.Hidden, a.Hidden, 3)
	m.up = b.Matrix("multi_modal_projector.linear_1", 4*a.Hidden, t.Hidden)
	m.down = b.Matrix("multi_modal_projector.linear_2", t.Hidden, t.Hidden)
	m.tokens, _ = b.Get("language_model.model.embed_tokens.weight", t.Vocab, t.Hidden).FloatTensor()
	a.PromptBatch, a.MaxLen = 4*block, 4*t.MaxLen
	t.Type, t.PromptBatch = Realtime, block
	m.audio, m.text = plan(b, a.Config, a.Window), plan(b, t.Config, t.Window)
	if b.Err != nil {
		return nil, b.Err
	}
	return m, nil
}

func (m *Transcriber) Bind(bind Bind) (err error) {
	if m.audio.run, err = bind(m.audio.plan); err == nil {
		m.text.run, err = bind(m.text.plan)
	}
	return err
}

func (m *Transcriber) Close() {
	m.audio.close()
	m.text.close()
	if m.Device != nil {
		m.Device.Close()
	}
	*m = Transcriber{}
}

// The conditioning vector depends only on the requested delay. Fold it
// into each feed-forward RMS gain once per delay change.
func (m *Transcriber) condition(ctx context.Context, delay int) error {
	if m.activeDelay == delay {
		return nil
	}
	setter, ok := m.text.run.(graph.VectorSetter)
	if !ok {
		return fmt.Errorf("backend does not support adaptive RMS normalization")
	}
	m.activeDelay = 0
	h := m.text.input.width
	time := make([]float32, h)
	for i := range h / 2 {
		s, c := math.Sincos(float64(delay) * math.Pow(10000, -float64(i)/float64(h/2)))
		time[i], time[i+h/2] = float32(c), float32(s)
	}
	z, gain := make([]float32, 32), make([]float32, h)
	for _, layer := range m.text.delay {
		if err := ctx.Err(); err != nil {
			return err
		}
		first, err := m.Weights.Read(layer.first)
		if err != nil {
			return err
		}
		dense.Multiply(z, time, first, 1, 32, h)
		activation.GELU(z, false)
		second, err := m.Weights.Read(layer.second)
		if err != nil {
			return err
		}
		dense.Multiply(gain, z, second, 1, h, 32)
		base, err := m.Weights.Read(layer.base)
		if err != nil {
			return err
		}
		for i, v := range base {
			gain[i] = (1 + gain[i]) * v
		}
		if err := setter.SetVector(layer.gain, gain); err != nil {
			return err
		}
	}
	m.activeDelay = delay
	return nil
}

// The two causal convolutions retain two mel frames and one hidden row.
// The transformer KV rings retain attention history independently.
type frontend struct {
	mel, hidden []float32
}

func (f *frontend) encode(r *audio.Run, m *Transcriber, samples []float32, pos, n int) ([]float32, error) {
	features := audio.StreamingMel(samples, 8*n)
	if f.mel == nil {
		f.mel = make([]float32, 2*audio.MelBins)
		f.hidden = make([]float32, m.conv1.Out)
	}
	x := r.Conv(append(f.mel, features...), m.conv1, 3, 0, 1, 8*n)
	if !r.OK() {
		return nil, r.Err
	}
	copy(f.mel, features[len(features)-len(f.mel):])
	activation.GELU(x, false)
	y := r.Conv(append(f.hidden, x...), m.conv2, 3, 0, 2, 4*n)
	if !r.OK() {
		return nil, r.Err
	}
	copy(f.hidden, x[len(x)-len(f.hidden):])
	activation.GELU(y, false)
	encoded, err := m.audio.forward(r.Ctx, y, pos*4)
	if err != nil {
		return nil, err
	}
	// Four adjacent time-major rows form one input to the projection.
	z := r.Linear(encoded, m.up)
	if !r.OK() {
		return nil, r.Err
	}
	activation.GELU(z, false)
	z = r.Linear(z, m.down)
	return z, r.Err
}

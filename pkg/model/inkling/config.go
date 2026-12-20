package inkling

import (
	"encoding/json"
	"errors"
	"math"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/graph"
)

// Each pass through the middle shares its layer weights with the first
// visit, while retaining a separate attention cache and convolution history.
type Config struct {
	MTP       *DraftConfig `json:"-"`
	Padded    int          `json:"vocab_size"`
	Vocab     int          `json:"unpadded_vocab_size"`
	Max       int          `json:"model_max_length"`
	Rel       int          `json:"d_rel"`
	Extent    int          `json:"rel_extent"`
	Window    int          `json:"sliding_window_size"`
	Local     []int        `json:"local_layer_ids"`
	SWAHeads  int          `json:"swa_num_attention_heads"`
	SWAKV     int          `json:"swa_num_key_value_heads"`
	SWADim    int          `json:"swa_head_dim"`
	Kernel    int          `json:"sconv_kernel_size"`
	Block     int          `json:"n_layers_per_attn_res_block"`
	ValueNorm bool         `json:"use_value_norm_no_gamma"`
	Normalize bool         `json:"attn_res_normalize_values"`
	QClip     float32      `json:"qk_l2_clip_threshold"`
	RClip     float32      `json:"rel_l2_clip_threshold"`
	Floor     int          `json:"log_scaling_n_floor"`
	Alpha     float32      `json:"log_scaling_alpha"`
	QBias     bool         `json:"q_bias"`
	OBias     bool         `json:"o_bias"`
	Experts   int          `json:"n_routed_experts"`
	TopK      int          `json:"num_experts_per_tok"`
	Shared    int          `json:"n_shared_experts"`
	GateCap   float32      `json:"mlp_gate_softcap"`
	UpCap     float32      `json:"mlp_up_softcap"`
	Scale     float32      `json:"route_scale"`
	Bias      bool         `json:"use_gate_bias"`
	Cap       float32      `json:"final_logit_softcapping"`
	Loop      struct {
		Start    int  `json:"core_start"`
		End      int  `json:"core_end"`
		Passes   int  `json:"num_passes"`
		Rank     int  `json:"gate_rank"`
		Variable bool `json:"is_varloop"`
	} `json:"loop_config"`
}

func Parse(data []byte) (graph.Config, *Config, error) {
	var top struct {
		EOS  int             `json:"eos_token_id"`
		Text json.RawMessage `json:"text_config"`
		MTP  *DraftConfig    `json:"mtp_config"`
	}
	var c graph.Config
	var m Config
	if err := json.Unmarshal(data, &top); err != nil {
		return c, nil, err
	}
	if err := json.Unmarshal(top.Text, &c); err != nil {
		return c, nil, err
	}
	if err := json.Unmarshal(top.Text, &m); err != nil {
		return c, nil, err
	}
	if c.Type != "inkling2_loop_text" {
		return c, nil, errors.New("expected inkling2_loop_text config")
	}
	c.Type, c.Vocab, c.EOS, c.MaxLen = "inkling2_loop", m.Vocab, top.EOS, m.Max
	m.MTP = top.MTP
	return c, &m, nil
}

func (m *Config) Validate(c graph.Config) error {
	l := m.Loop
	if m.Block < 1 || c.Layers < 3 || c.Layers > 128 || c.Layers%m.Block != 0 || c.Layers/m.Block > 8 || l.Variable ||
		l.Start < 1 || l.Start%m.Block != 0 || l.End <= l.Start || l.End >= c.Layers || l.End%m.Block != 0 || l.Passes < 2 || l.Passes > 8 || l.Rank <= 0 || l.Rank > 1024 {
		return errors.New("unsupported Inkling residual blocks or loop")
	}
	if c.Hidden <= 0 || c.Hidden > 16384 || c.Hidden%32 != 0 || c.Intermediate <= 0 || c.Intermediate > 65536 || c.Intermediate%32 != 0 ||
		c.Vocab <= 0 || c.Vocab > m.Padded || m.Padded > 1<<20 || c.Hidden > math.MaxUint32/m.Padded || c.MaxLen > 1<<20 ||
		c.Dim < 32 || c.Dim%32 != 0 || c.Dim > 256 || c.Heads <= 0 || c.Heads > 128 || c.KVHeads <= 0 || c.Heads%c.KVHeads != 0 ||
		c.Heads != m.SWAHeads || c.KVHeads != m.SWAKV || c.Dim != m.SWADim ||
		m.Kernel != 4 || m.QBias || m.OBias || !m.ValueNorm || !m.Normalize || m.QClip <= 0 || m.RClip <= 0 ||
		m.Floor != 8192 || m.Alpha != 0.1 || m.Extent < 1 || m.Extent > 16384 || m.Window < 1 || m.Window > 16384 || m.Rel != 16 || m.Cap <= 0 {
		return errors.New("unsupported Inkling attention or output configuration")
	}
	if !slices.IsSorted(m.Local) || len(m.Local) == 0 || m.Local[0] < 0 || m.Local[len(m.Local)-1] >= c.Layers || len(m.Local) != len(slices.Compact(slices.Clone(m.Local))) {
		return errors.New("invalid Inkling sliding layer list")
	}
	if m.Experts < 1 || m.Experts > 256 || m.TopK < 1 || m.TopK > min(8, m.Experts) || m.Shared != 0 || m.GateCap != 4 || m.UpCap != 25 || !m.Bias || m.Scale <= 0 ||
		m.Experts > math.MaxUint32/c.Hidden/(2*c.Intermediate) {
		return errors.New("unsupported Inkling experts or routing")
	}
	return nil
}

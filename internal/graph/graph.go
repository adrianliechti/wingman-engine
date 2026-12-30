// Package graph defines the operations shared by the CPU and GPU runners.
package graph

import "github.com/adrianliechti/wingman-engine/internal/checkpoint"

type Config struct {
	PromptBatch  int     `json:"-"` // runtime batch when sizing sliding KV ahead of GPU binding
	Type         string  `json:"model_type"`
	Hidden       int     `json:"hidden_size"`
	Intermediate int     `json:"intermediate_size"`
	Heads        int     `json:"num_attention_heads"`
	KVHeads      int     `json:"num_key_value_heads"`
	Layers       int     `json:"num_hidden_layers"`
	Dim          int     `json:"head_dim"`
	Vocab        int     `json:"vocab_size"`
	MaxLen       int     `json:"max_position_embeddings"`
	Epsilon      float32 `json:"rms_norm_eps"`
	Theta        float64 `json:"rope_theta"`
	Tied         bool    `json:"tie_word_embeddings"`
	EOS          int     `json:"eos_token_id"`
	Activation   string  `json:"hidden_act"`
	Sliding      bool    `json:"use_sliding_window"`
	Scaling      any     `json:"rope_scaling"`
	Quantization any     `json:"quantization_config"`
}

// Table supplies embeddings read on demand rather than bound as weights.
type Table interface {
	Open() error
	Close()
	Bytes() int64
	NewSession() TableSession
}

// TableSession holds one conversation's token history over the open shards.
type TableSession interface {
	Fetch(dst []float32, ids []int, pos int) error
	Resume(ids []int)
	Checkpoint(save bool)
	Rewind(count int)
}

// Draft is an optional predictor sharing the target's weights and buffers.
// Cache is the number of initial ops needed to prepare MTP's historical KV.
// A parallel drafter instead fills a complete masked block at once.
type Draft struct {
	Steps        []Step
	MarkovSteps  int // commands per recurrent proposal after the masked block
	Cache        int
	Block, Mask  int
	Pool         int // restart a partially filled predictor group on rewind
	Shortlist    int // optional proposal-only vocabulary cap
	SpecialStart int // end of ordinary text IDs (exclusive)
}

type Program struct {
	Draft               *Draft
	Config              Config
	Buffers             []*Buffer
	Steps               []Step
	Lexical             *Buffer
	Table               Table
	KVBytesPerToken     int64
	WindowBytesPerToken int64
	Window, Slots       int
	VisionAttention     bool // local attention can see all patches in the current image
	Output              int  // first operation needed only for the last token
	DensePrompt         bool // CPU can batch independent dense layers and attention
	AllRows             bool // return one output row per input token
}
type Packed interface {
	Format() string
	Size() int
	Load() (*checkpoint.Weight, error)
	LoadInto([]byte) error
}
type Buffer struct {
	N                    int
	KVRows               int // linear KV or predictor history, one row per position, no ring
	Name                 string
	Tensor               checkpoint.Tensor
	Packed               Packed
	Vector, Keep, Expert bool
	Mutable              bool // request-specific normalization gain
	CalibrationBits      int  // offline precision trial, never populates the disk cache
}
type Step struct {
	Kind                       string
	Dst, X, Y, W               *Buffer
	Groups, Width, Stride, Aux int
	Window, Slots              int
	MinPosition                int // skip batches ending before this zero-based position
	KVBits                     int
	Bidirectional              bool
	Iteration                  int     // one-based, sequential proposal within a masked block
	Indirect                   bool    // W lists the absolute key positions for this attention row
	Theta                      float64 // optional rotary base for this layer
	GELU                       bool    // GELU expert activation
	QueryScale                 float32
	Epsilon                    float32
}

func (b *Buffer) Bits(bits, expertBits int) int {
	if b.Keep || b.Vector {
		return 0
	}
	if b.CalibrationBits != 0 {
		return b.CalibrationBits
	}
	if b.Expert && expertBits != 0 {
		return expertBits
	}
	return bits
}

const (
	RMSCentered = iota
	RMSUnweighted
	RMSPlain
)

// Additional rope4 layouts for pre-norm attention without Q/K normalization.
// Keep in sync with kernels/attention/rope.inc.
const (
	RopeSplit = 9 + iota
	RopeAdjacent
	StoreValue
)

// Only activations have one row per token. KV slots are addressed by
// absolute position. Convolution, delta and pooling keep one history each.
func (p *Program) Pitches() map[*Buffer]int {
	step := make(map[*Buffer]int)
	for _, v := range p.Buffers {
		if v.Name == "" {
			step[v] = v.N
		}
	}
	ops := [][]Step{p.Steps}
	if p.Draft != nil {
		ops = append(ops, p.Draft.Steps)
	}
	for _, steps := range ops {
		for _, op := range steps {
			switch op.Kind {
			case "project", "rope4", "pack_kv", "tap", "m_norm", "ik_clip":
				if op.Stride != 0 {
					step[op.Dst] = 0
				}
			case "conv", "pool", "ik_conv":
				step[op.Dst] = op.Width
			case "delta", "m_gdp":
				step[op.Dst] = op.Groups
			}
		}
	}
	if !p.AllRows {
		step[p.Steps[len(p.Steps)-1].Dst] = 0
	}
	return step
}

// State is the persistent suffix of a recurrent activation. It excludes
// batched scratch rows and KV data, which remain valid up to the fork.
func (s Step) State() (int, int) {
	switch s.Kind {
	case "conv", "pool", "ik_conv":
		return s.Width, s.Dst.N - s.Width
	case "delta", "m_gdp":
		return s.Groups, s.Dst.N - s.Groups
	}
	return 0, 0
}

func (p *Program) Alloc(n int) *Buffer {
	b := &Buffer{N: n}
	p.Buffers = append(p.Buffers, b)
	return b
}

func (p *Program) Op(kind string, dst, x, y, w *Buffer, groups, width, stride, aux int) *Step {
	p.Steps = append(p.Steps, Step{Kind: kind, Dst: dst, X: x, Y: y, W: w, Groups: groups, Width: width, Stride: stride, Aux: aux})
	return &p.Steps[len(p.Steps)-1]
}

package checkpoint

import (
	"fmt"
	"slices"
)

// ModelOpt describes the quantization_config fields used by the NVIDIA
// Gemma 4 and Qwen4 releases. A recipe alone is insufficient; the planners
// also check each projection, block scale, global factor and table shard.
type ModelOpt struct {
	Method string     `json:"quant_method"`
	Algo   string     `json:"quant_algo"`
	KV     *quantizer `json:"kv_cache_scheme"`
	Groups map[string]struct {
		Weights quantizer `json:"weights"`
		Input   quantizer `json:"input_activations"`
		Targets []string  `json:"targets"`
	} `json:"config_groups"`
	Layers map[string]struct {
		Algo  string `json:"quant_algo"`
		Group int    `json:"group_size"`
	} `json:"quantized_layers"`
}

type quantizer struct {
	Type    string `json:"type"`
	Bits    int    `json:"num_bits"`
	Group   int    `json:"group_size"`
	Dynamic bool   `json:"dynamic"`
}

// These exports include an input scale for every quantized projection.
// Other NVFP4 families can legitimately omit that tensor.
func (s *Snapshot) ModelOptNVFP4(name string, rows, cols int) (*NVFP4, error) {
	f, err := s.NVFP4(name, rows, cols)
	if err != nil {
		return nil, err
	}
	if !f.Calibrated() {
		return nil, fmt.Errorf("%s: missing ModelOpt NVFP4 input scale", name)
	}
	return f, nil
}

func (m *ModelOpt) group(name string, bits, group int) bool {
	g := m.Groups[name]
	want := quantizer{Type: "float", Bits: bits, Group: group}
	return g.Weights == want && g.Input == want
}

// Gemma's FP8 KV setting describes the export recipe. Wingman loads the
// weights and manages its own KV precision independently.
func (m *ModelOpt) GemmaNVFP4() bool {
	return m.Method == "modelopt" && m.Algo == "NVFP4" && len(m.Layers) == 0 &&
		len(m.Groups) == 1 && m.group("group_0", 4, 16) && slices.Equal(m.Groups["group_0"].Targets, []string{"Linear"}) &&
		(m.KV == nil || *m.KV == (quantizer{Type: "float", Bits: 8}))
}

func (m *ModelOpt) QwenNVFP4(layers, lexical int) bool {
	if m.Method != "modelopt" || m.Algo != "MIXED_PRECISION" || m.KV != nil || len(m.Groups) != 2 ||
		!m.group("group_0", 4, 16) || !m.group("group_1", 8, 0) || layers < 1 || layers > 512 || len(m.Layers) != layers+1 {
		return false
	}
	table := fmt.Sprintf("model.language_model.layers.%d.ple.ple_embedding.ngram_embedding", lexical)
	if q := m.Layers[table]; q.Algo != "FP8" || q.Group != 0 || !slices.Equal(m.Groups["group_1"].Targets, []string{table}) {
		return false
	}
	var targets []string
	for i := range layers {
		name := fmt.Sprintf("model.language_model.layers.%d.mlp.experts", i)
		if q := m.Layers[name]; q.Algo != "NVFP4" || q.Group != 16 {
			return false
		}
		targets = append(targets, name)
	}
	slices.Sort(targets)
	got := slices.Clone(m.Groups["group_0"].Targets)
	slices.Sort(got)
	return slices.Equal(targets, got)
}

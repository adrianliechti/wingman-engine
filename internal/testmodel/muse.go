package testmodel

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
)

// Muse exercises both rotary sliding and unrotated full attention, including
// multi-group matrices, negative fractional offsets and a tiny 7-token window.
func Muse(dir string) error      { return muse(dir, false, false) }
func MuseNVFP4(dir string) error { return muse(dir, true, false) }

// Assistant is paired with Muse or MuseNVFP4. It keeps the two real
// attention paths and selector rank, with small channel dimensions.
func Assistant(dir string, nv bool) error { return muse(dir, nv, true) }

func muse(dir string, nv, draft bool) error {
	write := func(name string, v any) error {
		data, err := json.Marshal(v)
		if err != nil {
			return err
		}
		return os.WriteFile(filepath.Join(dir, name), data, 0600)
	}
	if err := writeTokenizer(write, []string{"<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"}); err != nil {
		return err
	}
	cfg := `{"model_type":"muse_glimmer","quantization_config":{"quant_method":"fractional_q4","format":"packed","bits":4,"group_size":256},
    "text_config":{"model_type":"muse_glimmer_text","hidden_size":256,"intermediate_size":512,"hidden_activation":"silu","num_hidden_layers":2,
    "num_attention_heads":2,"head_dim":128,"num_key_value_heads":1,"vocab_size":288,"bos_token_id":256,"eos_token_id":257,
    "layer_types":["sliding_attention","full_attention"],"sliding_window":7,"layer_rope_theta":[500000,0],
    "rope_parameters":{"rope_type":"default","rope_theta":500000},"max_position_embeddings":1024,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,
    "qk_scale_factor":3.87,"output_multiplier":0.196116135,"final_logit_softcapping":20}}`
	if nv {
		cfg = strings.Replace(cfg, `"quant_method":"fractional_q4","format":"packed","bits":4,"group_size":256`, `"quant_method":"modelopt","quant_algo":"MIXED_PRECISION"`, 1)
	}
	if draft {
		quant := `{"quant_method":"fractional_q4","format":"packed","bits":4,"group_size":256}`
		if nv {
			quant = `{"quant_method":"modelopt","quant_algo":"W4A16_NVFP4","group_size":16}`
		}
		cfg = `{"architectures":["DFlash2DraftModel"],"num_target_layers":2,"hidden_size":256,"vocab_size":288,
        "num_hidden_layers":2,"intermediate_size":512,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":128,
        "hidden_act":"silu","layer_types":["sliding_attention","sliding_attention"],"sliding_window":7,"rms_norm_eps":1e-5,
        "rope_parameters":{"rope_type":"default","rope_theta":500000},"max_position_embeddings":1024,"quantization_config":` + quant + `,
        "dflash_config":{"block_size":16,"mask_token_id":260,"target_layer_ids":[0,1],"conv_kernel_size":2,
        "conv_group_size":16,"selector_rank":256,"selector_top_k":16}}`
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfg), 0600); err != nil {
		return err
	}
	rng := rand.New(rand.NewPCG(221, 43))
	fields := map[string]any{}
	var body []byte
	tensor := func(name, dtype string, shape []int, offset int) {
		fields[name] = map[string]any{"shape": shape, "dtype": dtype, "data_offsets": []int{offset, len(body)}}
	}
	bf16 := func(name string, gain float32, shape ...int) {
		start := len(body)
		size := 1
		for _, n := range shape {
			size *= n
		}
		for range size {
			body = binary.LittleEndian.AppendUint16(body, uint16(math.Float32bits(gain+0.1*(rng.Float32()-0.5))>>16))
		}
		tensor(name, "BF16", shape, start)
	}
	matrix := func(name string, n, k int) {
		start := len(body)
		for range n * k / 8 {
			body = binary.LittleEndian.AppendUint32(body, rng.Uint32())
		}
		if nv {
			tensor(name+".weight", "U8", []int{n, k / 2}, start)
			start = len(body)
			for range n * k / 16 {
				body = append(body, byte(rng.Uint32()%48+24))
			}
			tensor(name+".weight_scale", "F8_E4M3", []int{n, k / 16}, start)
			body = binary.LittleEndian.AppendUint32(body, math.Float32bits(0.012))
			tensor(name+".weight_scale_2", "F32", []int{1}, len(body)-4)
			if !draft && strings.Contains(name, ".mlp.") {
				body = binary.LittleEndian.AppendUint32(body, math.Float32bits(1.0/256))
				tensor(name+".input_scale", "F32", []int{}, len(body)-4)
			}
			return
		}
		tensor(name+".weight_packed", "U8", []int{n, k / 2}, start)
		for i, suffix := range []string{"scale", "offset"} {
			start = len(body)
			for range n * k / 256 {
				v := []uint16{0x2200, 0xc760}[i] + uint16(rng.Uint32()%64)
				body = binary.LittleEndian.AppendUint16(body, v)
			}
			tensor(name+".weight_"+suffix, "F16", []int{n, k / 256}, start)
		}
	}
	vector := func(name string, gain float32) { bf16(name+".weight", gain, 256) }
	if draft {
		matrix("fc", 256, 512)
		vector("hidden_norm", 1)
		for i := range 2 {
			pre := fmt.Sprintf("layers.%d.", i)
			vector(pre+"input_layernorm", 1)
			vector(pre+"post_attention_layernorm", 1)
			for _, body := range []string{"attention", "mlp"} {
				bf16(pre+body+"_conv.base_kernel", 0.1, 2, 2, 256)
				bf16(pre+body+"_conv.kernel_projection.weight", 0, 64, 256)
			}
			for _, name := range []string{"q", "k"} {
				bf16(pre+"self_attn."+name+"_norm.weight", 1, 128)
			}
			matrix(pre+"self_attn.q_proj", 256, 256)
			matrix(pre+"self_attn.k_proj", 128, 256)
			matrix(pre+"self_attn.v_proj", 128, 256)
			matrix(pre+"self_attn.o_proj", 256, 256)
			matrix(pre+"mlp.gate_proj", 512, 256)
			matrix(pre+"mlp.up_proj", 512, 256)
			matrix(pre+"mlp.down_proj", 256, 512)
		}
		vector("norm", 1)
		bf16("candidate_selector.predecessor_codebook", 0, 288, 256)
		bf16("candidate_selector.successor_codebook", 0, 288, 256)
		bf16("candidate_selector.hidden_projection.weight", 0, 256, 256)
	} else {
		const base = "model.language_model."
		matrix(base+"embed_tokens", 288, 256)
		for i := range 2 {
			pre := fmt.Sprintf("%slayers.%d.", base, i)
			for _, name := range []string{"input", "post_attention", "pre_feedforward", "post_feedforward"} {
				vector(pre+name+"_layernorm", 0)
			}
			for _, name := range []string{"q", "k", "v", "gate", "o"} {
				n := 256
				if name == "k" || name == "v" {
					n = 128
				}
				matrix(pre+"self_attn."+name+"_proj", n, 256)
			}
			matrix(pre+"mlp.gate_proj", 512, 256)
			matrix(pre+"mlp.up_proj", 512, 256)
			matrix(pre+"mlp.down_proj", 256, 512)
		}
		vector(base+"norm", 1)
		matrix("lm_head", 288, 256)
	}
	header, err := json.Marshal(fields)
	if err != nil {
		return err
	}
	for len(header)%8 != 0 {
		header = append(header, ' ')
	}
	file := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
	return os.WriteFile(filepath.Join(dir, "model.safetensors"), append(append(file, header...), body...), 0600)
}

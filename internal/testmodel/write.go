// Package testmodel writes a small, deterministic safetensors fixture.
// It exercises the real loader and kernels without distributing model data.
package testmodel

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
)

// Write builds a deterministic chat demo. Random uses an unrestricted
// output head for numerical comparisons across all token logits.
func Write(dir string) error  { return build(dir, true, 32, 16, false, false) }
func Random(dir string) error { return build(dir, false, 32, 16, false, false) }

// Vision adds a single Qwen vision block and a temporal patch projector.
func Vision(dir string) error { return build(dir, false, 32, 16, false, true) }

// Wide exercises the 128-channel recurrent state, vector attention and
// 4-bit mixer projections while keeping the checkpoint small.
func Wide(dir string) error { return build(dir, false, 128, 64, false, false) }

// Compact exercises the production Qwen4 block budget and attention
// dimensions while keeping the embedding and feed-forward layers tiny.
func Compact(dir string) error { return build(dir, false, 256, 64, false, false) }

// MTP adds one independent predictor layer with the shared token embedding and head.
func MTP(dir string) error { return build(dir, false, 128, 64, true, false) }

func build(dir string, demo bool, dim, rank int, mtp, vision bool) error {
	if err := os.MkdirAll(dir, 0755); err != nil {
		return err
	}
	write := func(name string, x any) error {
		data, err := json.Marshal(x)
		if err != nil {
			return err
		}
		return os.WriteFile(filepath.Join(dir, name), data, 0644)
	}
	tokens := []string{"<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"}
	vocab := 268
	visual := ""
	if vision {
		tokens = append(tokens, "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>")
		vocab += 4
		visual = `"vision_config":{"depth":1,"hidden_size":8,"intermediate_size":16,"num_heads":2,"patch_size":2,"spatial_merge_size":2,"temporal_patch_size":2,"num_position_embeddings":16},`
	}
	if err := writeTokenizer(write, tokens); err != nil {
		return err
	}
	// The wide fixture exercises four query heads sharing one KV
	// head, including the sparse grouped-value path on Metal.
	heads, limit, budget := 2, 512, 4
	if dim == 128 && !mtp {
		heads = 4
	} else if dim == 256 {
		heads, limit, budget = 8, 4112, 2048
	}
	predictor := ""
	if mtp {
		predictor = `"mtp_num_hidden_layers":1,"mtp":{"layer_types":["full_attention"],"rope_theta":10000000},`
	}
	cfg := fmt.Sprintf(`{"model_type":"qwen4_moe",%[6]s"text_config":{
 "model_type":"qwen4_moe_text","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":%[5]d,"num_key_value_heads":1,"head_dim":%[1]d,
 "eos_token_id":257,"vocab_size":%[7]d,"rms_norm_eps":0.000001,"max_position_embeddings":%[8]d,"indexer_budget":%[9]d,"indexer_head_dim":%[2]d,"indexer_n_heads":2,"indexer_kv_heads":1,"indexer_compress_ratio":4,
 "layer_types":["linear_attention","full_attention"],"moe_intermediate_size":64,"shared_expert_intermediate_size":64,
 "num_experts":4,"num_experts_per_tok":2,"output_gate_type":"sigmoid","hc_count":4,"hc_lowrank":%[3]d,
 "linear_conv_kernel_dim":4,"linear_key_head_dim":%[1]d,"linear_value_head_dim":%[1]d,"linear_num_key_heads":1,"linear_num_value_heads":2,
 "ple_layer_ids":[1],"ple_conv_kernel_size":4,"ple_embed_dim":64,"ngram_size":3,"heads_per_ngram":1,"split_ngram_parts":2,
 %[4]s"rope_parameters":{"partial_rotary_factor":0.25,"rope_type":"default","rope_theta":10000000}}}`, dim, dim/2, rank, predictor, heads, visual, vocab, limit, budget)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfg), 0600); err != nil {
		return err
	}
	index := map[string]string{}
	rng := rand.New(rand.NewPCG(55, 31))
	fields := map[string]any{}
	var payload []byte
	flush := func(shard int) error {
		file := fmt.Sprintf("model-%05d-of-00002.safetensors", shard)
		for k := range fields {
			index[k] = file
		}
		header, err := json.Marshal(fields)
		if err != nil {
			return err
		}
		for len(header)%8 != 0 {
			header = append(header, ' ')
		}
		data := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
		data = append(append(data, header...), payload...)
		fields = map[string]any{}
		payload = nil
		return os.WriteFile(filepath.Join(dir, file), data, 0600)
	}
	record := func(name, dtype string, shape []int, offset int) {
		fields[name] = map[string]any{"shape": shape, "dtype": dtype, "data_offsets": []int{offset, len(payload)}}
	}
	add := func(name string, shape ...int) {
		start, n := len(payload), 1
		for _, d := range shape {
			n *= d
		}
		for i := range n {
			v := (rng.Float32() - 0.5) * 0.3
			if len(shape) == 1 && name == "model.language_model.layers.0.linear_attn.norm.weight" {
				v += 1
			}
			if demo {
				// The chat prefix ends in </think>. Make this token, O and K
				// dominate three different coordinates in the output head.
				switch name {
				case "model.language_model.embed_tokens.weight":
					if i%64 == i/64%64 {
						v += 6
					}
				case "lm_head.weight":
					v = 0
					if i == 'O'*64+259%64 || i == 'K'*64+'O'%64 || i == 257*64+'K'%64 {
						v = 1
					}
				}
			}
			payload = binary.LittleEndian.AppendUint16(payload, uint16(math.Float32bits(v)>>16))
		}
		record(name, "BF16", shape, start)
	}
	const base = "model.language_model."
	add(base+"embed_tokens.weight", vocab, 64)
	add("lm_head.weight", vocab, 64)
	if vision {
		affine := func(name string, shape ...int) {
			add("model.visual."+name+".weight", shape...)
			add("model.visual."+name+".bias", shape[0])
		}
		affine("patch_embed.proj", 8, 3, 2, 2, 2)
		add("model.visual.pos_embed.weight", 16, 8)
		affine("blocks.0.norm1", 8)
		affine("blocks.0.norm2", 8)
		affine("blocks.0.attn.qkv", 24, 8)
		affine("blocks.0.attn.proj", 8, 8)
		affine("blocks.0.mlp.linear_fc1", 16, 8)
		affine("blocks.0.mlp.linear_fc2", 8, 16)
		affine("merger.norm", 8)
		affine("merger.linear_fc1", 32, 32)
		affine("merger.linear_fc2", 64, 32)
	}
	hc := func(p string, final bool) {
		add(p+"hc_norm.weight", 256)
		add(p+"input_mix_weight_down.weight", rank, 256)
		add(p+"input_mix_weight_up.weight", 256, rank)
		if !final {
			add(p+"block_inject_weight.weight", 4, 256)
		}
	}
	hc(base+"hyper_connection_mixer.", true)
	layer := func(p string) {
		hc(p+"attn_hyper_connection.", false)
		hc(p+"mlp_hyper_connection.", false)
		m := p + "mlp."
		add(m+"gate.weight", 4, 64)
		add(m+"shared_expert_gate.weight", 1, 64)
		for _, proj := range []string{"gate", "up", "down"} {
			add(m+"shared_expert."+proj+"_proj.weight", 64, 64)
		}
		add(m+"experts.gate_up_proj", 4, 128, 64)
		add(m+"experts.down_proj", 4, 64, 64)
	}
	for i := range 2 {
		layer(fmt.Sprintf("%slayers.%d.", base, i))
	}
	if mtp {
		layer("mtp.layers.0.")
		hc("mtp.hyper_connection_mixer.", true)
		add("mtp.pre_fc_norm_embedding.weight", 64)
		add("mtp.pre_fc_norm_hidden.weight", 256)
		add("mtp.fc_hidden.weight", 64, 64)
		add("mtp.fc_embedding.weight", 64, 64)
	}
	if err := flush(1); err != nil {
		return err
	}
	a := base + "layers.0.linear_attn."
	add(a+"A_log", 2)
	add(a+"dt_bias", 2)
	add(a+"conv1d.weight", 4*dim, 1, 4)
	add(a+"in_proj_qkv.weight", 4*dim, 64)
	add(a+"in_proj_z.weight", 2*dim, 64)
	add(a+"in_proj_a.weight", 2, 64)
	add(a+"in_proj_b.weight", 2, 64)
	add(a+"out_proj.weight", 64, 2*dim)
	add(a+"norm.weight", dim)
	a = base + "layers.1.self_attn."
	add(a+"indexer.index_qk_proj.weight", 3*dim/2, 64)
	add(a+"indexer.q_layernorm.weight", dim/2)
	add(a+"indexer.k_layernorm.weight", dim/2)
	attention := func(a string) {
		add(a+"q_norm.weight", dim)
		add(a+"k_norm.weight", dim)
		add(a+"q_proj.weight", 2*heads*dim, 64)
		add(a+"k_proj.weight", dim, 64)
		add(a+"v_proj.weight", dim, 64)
		add(a+"o_proj.weight", 64, heads*dim)
	}
	attention(a)
	if mtp {
		attention("mtp.layers.0.self_attn.")
		add("mtp.layers.0.self_attn.indexer.index_qk_proj.weight", 3*dim/2, 64)
		add("mtp.layers.0.self_attn.indexer.q_layernorm.weight", dim/2)
		add("mtp.layers.0.self_attn.indexer.k_layernorm.weight", dim/2)
	}
	ple := base + "layers.0.ple."
	add(ple+"key_proj.weight", 256, 64)
	add(ple+"value_proj.weight", 64, 64)
	for _, name := range []string{"query", "key", "conv"} {
		add(ple+"norm_"+name+".weight", 256)
	}
	add(ple+"conv1d.weight", 256, 1, 4)
	ple += "ple_embedding."
	for i := range 2 {
		add(fmt.Sprintf("%sngram_embedding.shard_%d.weight", ple, i), 16, 32)
	}
	meta := func(name string, data ...int64) {
		start := len(payload)
		for _, x := range data {
			payload = binary.LittleEndian.AppendUint64(payload, uint64(x))
		}
		record(ple+name, "I64", []int{len(data)}, start)
	}
	meta("layer_multipliers", 31, 59, 67)
	meta("ngram_heads_offsets", 0, 15)
	meta("ngram_heads_vocab_sizes", 15, 17)
	if err := flush(2); err != nil {
		return err
	}
	return write("model.safetensors.index.json", map[string]any{"weight_map": index})
}

func writeTokenizer(write func(string, any) error, tokens []string) error {
	alphabet := map[string]int{}
	extra := rune(256)
	for i := 0; i < 256; i++ {
		r := rune(i)
		if i < 33 || (i > 126 && i < 161) || i == 173 {
			r = extra
			extra++
		}
		alphabet[string(r)] = i
	}
	alphabet["he"], alphabet["hel"], alphabet["hello"], alphabet["lo"] = 264, 265, 266, 267
	var added []map[string]any
	for i, token := range tokens {
		id := 256 + i
		if id >= 264 {
			id += 4 // leave the four BPE merges above intact
		}
		added = append(added, map[string]any{"id": id, "content": token, "special": i < 2})
	}
	return write("tokenizer.json", map[string]any{
		"model":        map[string]any{"type": "BPE", "vocab": alphabet, "merges": []any{"h e", []string{"he", "l"}, "l o", "hel lo"}},
		"added_tokens": added,
	})

}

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

// Inkling uses two layers per residual block, three passes through the
// middle two blocks, and both shipping expert encodings. The short window
// makes even a tiny prompt exercise the global and local attention paths.
func Inkling(dir string) error {
	write := func(name string, x any) error {
		data, err := json.Marshal(x)
		if err != nil {
			return err
		}
		return os.WriteFile(filepath.Join(dir, name), data, 0600)
	}
	if err := writeTokenizer(write, []string{"<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>", "<|content_text|>", "<|content_thinking|>", "<|end_message|>", "<|content_model_end_sampling|>", "<|content_xml|>", "<|content_invoke_tool_json|>"}); err != nil {
		return err
	}
	cfg := `{"model_type":"inkling2_loop","eos_token_id":263,
 "mtp_config":{"hidden_size":64,"num_hidden_layers":3,"num_attention_heads":3,"num_key_value_heads":1,
 "head_dim":32,"intermediate_size":128,"max_position_embeddings":2112,"rms_norm_eps":0.000001,
 "rope_theta":1000000,"local_layer_ids":[0,2],"sliding_window_size":7,"block_size":8,
 "markov_rank":32,"markov_head_type":"rnn_hidden","target_layer_ids":[1,7,13,16]},
 "text_config":{
 "model_type":"inkling2_loop_text","model_max_length":2112,"hidden_size":64,"intermediate_size":64,
 "num_hidden_layers":8,"vocab_size":288,"unpadded_vocab_size":270,"rms_norm_eps":0.000001,
 "num_attention_heads":3,"num_key_value_heads":1,"head_dim":32,"swa_num_attention_heads":3,
 "swa_num_key_value_heads":1,"swa_head_dim":32,"local_layer_ids":[0,2,4,6],"sliding_window_size":7,
 "sconv_kernel_size":4,"d_rel":16,"rel_extent":11,"log_scaling_n_floor":8192,"log_scaling_alpha":0.1,
 "qk_l2_clip_threshold":1.5,"rel_l2_clip_threshold":1.0,"use_value_norm_no_gamma":true,
 "n_layers_per_attn_res_block":2,"attn_res_normalize_values":true,"final_logit_softcapping":30,
 "n_routed_experts":4,"num_experts_per_tok":2,"mlp_gate_softcap":4,"mlp_up_softcap":25,"route_scale":8,"use_gate_bias":true,
 "loop_config":{"core_start":2,"core_end":6,"num_passes":3,"gate_rank":32}}}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfg), 0600); err != nil {
		return err
	}
	rng := rand.New(rand.NewPCG(704, 119))
	fields := map[string]any{}
	prefix := "model.llm."
	var data []byte
	tensor := func(name, dtype string, base float32, shape ...int) {
		n := 1
		for _, v := range shape {
			n *= v
		}
		start := len(data)
		for element := range n {
			v := base + .12*(rng.Float32()-.5)
			// Make the predecessor significant enough to change the
			// winner at successive mask positions in the tiny head.
			if name == "markov_head.markov_w1.weight" || name == "markov_head.rnn_proj.weight" && element%192 < 64 || name == "markov_head.hidden_out.weight" {
				v *= 12
			}
			switch dtype {
			case "BF16":
				data = binary.LittleEndian.AppendUint16(data, uint16(math.Float32bits(v)>>16))
			case "F32":
				data = binary.LittleEndian.AppendUint32(data, math.Float32bits(v))
			case "U8", "F8_E4M3":
				if base == 0 {
					data = append(data, byte(rng.Uint32()))
				} else {
					octet := byte(base) + byte(rng.Uint32()%4)
					if base == 48 && rng.Uint32()%2 != 0 {
						octet |= 128
					}
					data = append(data, octet)
				}
			}
		}
		fields[prefix+name] = map[string]any{"shape": shape, "dtype": dtype, "data_offsets": []int{start, len(data)}}
	}
	dense := func(name string, shape ...int) { tensor(name, "BF16", 0, shape...) }
	gain := func(name string, shape ...int) { tensor(name, "BF16", 1, shape...) }
	dense("embed.weight", 288, 64)
	gain("embed_norm.weight", 64)
	dense("unembed.weight", 288, 64)
	gain("norm.weight", 64)
	tensor("middle_cycle_cross_pass_queries", "F32", 0, 8, 64)
	tensor("middle_cycle_cross_pass_kv_queries", "F32", 0, 8, 64)
	tensor("attn_res.output_query", "F32", 0, 64)
	for i := range 8 {
		pre := fmt.Sprintf("layers.%d.", i)
		a := pre + "attn."
		tensor(fmt.Sprintf("attn_res.mlp_queries.%d", i), "F32", 0, 64)
		if i > 0 {
			shape := []int{64}
			if i%2 == 1 {
				shape = []int{3, 64}
			}
			tensor(fmt.Sprintf("attn_res.attn_queries.%d", i-1), "F32", 0, shape...)
		}
		if i%2 == 0 {
			gain(pre+"attn_norm.weight", 64)
		} else {
			for _, n := range []string{"q", "k", "v"} {
				gain(pre+n+"_input_norm.weight", 64)
			}
		}
		if i >= 2 && i < 6 {
			for _, n := range []string{"attn", "k", "v", "mlp"} {
				x := pre + "controllers." + n + "."
				dense(x+"down_weight", 32, 128)
				dense(x+"forget_weight", 64, 32)
				dense(x+"gain_weight", 64, 32)
			}
		}
		dense(a+"wq_du.weight", 96, 64)
		dense(a+"wk_dv.weight", 32, 64)
		dense(a+"wv_dv.weight", 32, 64)
		dense(a+"wr_du.weight", 48, 64)
		dense(a+"wo_ud.weight", 64, 96)
		dense(a+"gate_attn.weight", 96, 64)
		dense(a+"attn_sink_proj.weight", 3, 64)
		gain(a+"q_l2_clip.scale", 3, 32)
		gain(a+"rel_l2_clip.scale", 3, 16)
		dense(a+"rel_logits_proj.proj", 16, 11)
		for _, n := range []string{"k", "v"} {
			conv := a + n + "_sconv."
			if i%2 == 0 {
				dense(conv+"weight", 32, 1, 4)
			} else {
				dense(conv+"weight_proj", 4, 64)
				dense(conv+"static_w", 4, 32)
			}
		}
		dense(pre+"attn_sconv.weight", 64, 1, 4)
		dense(pre+"mlp_sconv.weight", 64, 1, 4)
		gain(pre+"mlp_norm.weight", 64)
		dense(pre+"mlp.gate.weight", 4, 64)
		tensor(pre+"mlp.gate.bias", "F32", 0, 4)
		for j, kind := range []string{"w13_weight", "w2_weight"} {
			name := pre + "mlp.experts." + kind
			rows := 128 >> j
			if i < 6 {
				tensor(name, "U8", 0, 4, rows, 32)
				tensor(name+"_scale", "F8_E4M3", 40, 4, rows, 4)
				tensor(name+"_amax", "F32", 0.5, 4)
				tensor(name+"_outer_scale_denominator", "F32", 16, 1)
			} else {
				tensor(name, "F8_E4M3", 48, 4, rows, 64)
				tensor(name+"_scale", "U8", 121, 4, rows, 2)
			}
		}
	}
	save := func(filename string) error {
		header, err := json.Marshal(fields)
		if err != nil {
			return err
		}
		for len(header)%8 != 0 {
			header = append(header, ' ')
		}
		file := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
		return os.WriteFile(filepath.Join(dir, filename), append(append(file, header...), data...), 0600)
	}
	if err := save("model.safetensors"); err != nil {
		return err
	}
	fields, data, prefix = map[string]any{}, nil, ""
	dense("mask_embed", 64)
	dense("fuse_weight", 4, 4)
	gain("norm.weight", 64)
	for i := range 3 {
		name := fmt.Sprintf("layers.%d.", i)
		gain(name+"dflare_norm.weight", 64)
		gain(name+"input_layernorm.weight", 64)
		gain(name+"post_attention_layernorm.weight", 64)
		for _, proj := range []string{"k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx"} {
			dense(name+"self_attn."+proj+".weight", 32, 64)
		}
		for _, norm := range []string{"k_norm", "q_norm", "k_norm_ctx"} {
			gain(name+"self_attn."+norm+".weight", 32)
		}
		dense(name+"self_attn.q_proj.weight", 96, 64)
		dense(name+"self_attn.o_proj.weight", 64, 96)
		dense(name+"mlp.gate_proj.weight", 128, 64)
		dense(name+"mlp.up_proj.weight", 128, 64)
		dense(name+"mlp.down_proj.weight", 64, 128)
	}
	gain("markov_head.dflare_norm.weight", 64)
	dense("markov_head.markov_w1.weight", 288, 32)
	dense("markov_head.rnn_proj.weight", 96, 192)
	dense("markov_head.rnn_proj.bias", 96)
	dense("markov_head.hidden_out.weight", 64, 32)
	dense("markov_head.hidden_out.bias", 64)
	return save("mtp.safetensors")
}

package testmodel

import (
	"fmt"
	"os"
	"path/filepath"
)

// Gemma has both attention layouts, a shared full-attention K/V projection,
// and either a tied vocabulary head or the Decision fusion and marker rows.
func Gemma(dir string, moe, decision bool) error {
	const vocab, hidden, ffn, markers = 384, 64, 128, 267
	write := writeJSON(dir)
	tokens := map[string]int{
		"<bos>": 2, "<eos>": 1, "<|tool>": 46, "<tool|>": 47, "<|tool_call>": 48, "<tool_call|>": 49,
		"<|tool_response>": 50, "<tool_response|>": 51, `<|"|>`: 52, "<|think|>": 98, "<|channel>": 100, "<channel|>": 101,
		"<|turn>": 105, "<turn|>": 106, "<|image>": 110, "<image|>": 111, "<|image|>": 112, "<|video|>": 113,
	}
	arch := "Gemma4ForConditionalGeneration"
	if decision {
		arch = "JinaDecisionV1ForDecision"
		for i := range 255 {
			tokens[fmt.Sprintf("<|choice_%d|>", i)] = vocab + i
		}
		for i := range 10 {
			tokens[fmt.Sprintf("<|level_%d|>", i)] = vocab + 255 + i
		}
		tokens["<|yes|>"], tokens["<|no|>"] = vocab+265, vocab+266
		if err := write("decision_config.json", map[string]any{"temperatures": map[string]float64{"noul": .174, "score": .603, "choice": .86}}); err != nil {
			return err
		}
	}
	var added []map[string]any
	for token, id := range tokens {
		added = append(added, map[string]any{"id": id, "content": token, "special": true})
	}
	alphabet := map[string]int{"▁": 3, "a": 4, "▁a": 5}
	for i := range 256 {
		alphabet[fmt.Sprintf("<0x%02X>", i)] = 128 + i
	}
	if err := write("tokenizer.json", map[string]any{
		"model": map[string]any{"type": "BPE", "vocab": alphabet, "merges": [][]string{{"▁", "a"}}, "byte_fallback": true}, "added_tokens": added,
	}); err != nil {
		return err
	}
	dims := []int{128, 512}
	if decision {
		dims = []int{32, 64}
	}
	cfg := fmt.Sprintf(`{"model_type":"gemma4","architectures":[%q],"eos_token_id":[1,106,50],
	"text_config":{"model_type":"gemma4_text","hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,
	"head_dim":%d,"global_head_dim":%d,"num_attention_heads":2,"num_key_value_heads":1,"num_global_key_value_heads":1,
	"vocab_size":384,"bos_token_id":2,"eos_token_id":1,"max_position_embeddings":4096,"rms_norm_eps":1e-6,"tie_word_embeddings":true,
	"attention_k_eq_v":true,"use_bidirectional_attention":"vision","hidden_activation":"gelu_pytorch_tanh",
	"layer_types":["sliding_attention","full_attention"],"sliding_window":16,"final_logit_softcapping":30,
	"rope_parameters":{"sliding_attention":{"rope_type":"default","rope_theta":10000},"full_attention":{"rope_type":"proportional","rope_theta":1000000,"partial_rotary_factor":0.25}},
	"enable_moe_block":%t,"num_experts":4,"top_k_experts":2,"moe_intermediate_size":64},
	"vision_config":{"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"hidden_size":16,"intermediate_size":32,
	"patch_size":2,"pooling_kernel_size":3,"position_embedding_size":1024,"rms_norm_eps":1e-6,"standardize":true,"rope_parameters":{"rope_theta":100}}}`, arch, dims[0], dims[1], moe)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfg), 0600); err != nil {
		return err
	}
	s := newShard(827)
	const base = "model.language_model."
	s.add(base+"embed_tokens.weight", vocab, hidden)
	s.add(base+"norm.weight", hidden)
	for i, d := range dims {
		p := fmt.Sprintf("%slayers.%d.", base, i)
		for _, name := range []string{"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"} {
			s.add(p+name+".weight", hidden)
		}
		s.add(p+"layer_scalar", 1)
		a := p + "self_attn."
		s.add(a+"q_norm.weight", d)
		s.add(a+"k_norm.weight", d)
		s.add(a+"q_proj.weight", 2*d, hidden)
		s.add(a+"k_proj.weight", d, hidden)
		if i == 0 {
			s.add(a+"v_proj.weight", d, hidden)
		}
		s.add(a+"o_proj.weight", hidden, 2*d)
		s.add(p+"mlp.gate_proj.weight", ffn, hidden)
		s.add(p+"mlp.up_proj.weight", ffn, hidden)
		s.add(p+"mlp.down_proj.weight", hidden, ffn)
		if moe {
			s.add(p+"router.scale", hidden)
			s.add(p+"router.per_expert_scale", 4)
			s.add(p+"router.proj.weight", 4, hidden)
			for _, name := range []string{"post_feedforward_layernorm_1", "pre_feedforward_layernorm_2", "post_feedforward_layernorm_2"} {
				s.add(p+name+".weight", hidden)
			}
			s.add(p+"experts.gate_up_proj", 4, 128, hidden)
			s.add(p+"experts.down_proj", 4, hidden, 64)
		}
	}
	if decision {
		s.add(base+"embed_tokens.fusion_embedding.weight", markers, hidden)
		s.add("marker_head.weight", markers, hidden)
	} else {
		gemmaVision(s)
	}
	return s.save(dir, "model.safetensors")
}

func gemmaVision(s *shard) {
	const base = "model.vision_tower."
	s.add(base+"patch_embedder.input_proj.weight", 16, 12)
	s.add(base+"patch_embedder.position_embedding_table", 2, 1024, 16)
	s.add(base+"std_bias", 16)
	s.add(base+"std_scale", 16)
	s.add("model.embed_vision.embedding_projection.weight", 64, 16)
	const p = base + "encoder.layers.0."
	for _, name := range []string{"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"} {
		s.add(p+name+".weight", 16)
	}
	s.add(p+"self_attn.q_norm.weight", 8)
	s.add(p+"self_attn.k_norm.weight", 8)
	for _, proj := range []string{"q", "k", "v", "o"} {
		s.add(p+"self_attn."+proj+"_proj.linear.weight", 16, 16)
	}
	s.add(p+"mlp.gate_proj.linear.weight", 32, 16)
	s.add(p+"mlp.up_proj.linear.weight", 32, 16)
	s.add(p+"mlp.down_proj.linear.weight", 16, 32)
}

package testmodel

// Clipstral builds a small model with all three embedding towers.
func Clipstral(dir string) error {
	write := writeJSON(dir)
	config := map[string]any{
		"model_type": "mistral_contrastive", "text_vocab_size": 288, "eos_token_id": 257, "projection_dim": 64,
		"patch_size": 14, "num_channels": 3, "spatial_merge_size": 2, "ln_pre": true,
		"temporal_num_hidden_layers": 1, "temporal_num_attention_heads": 1, "temporal_mlp_ratio": 2, "temporal_rope_theta": 10000,
	}
	s := newShard(42)
	for _, name := range []string{"text", "vision"} {
		config[name+"_dim"] = 64
		config[name+"_head_dim"] = 64
		config[name+"_num_hidden_layers"] = 1
		config[name+"_num_attention_heads"] = 1
		config[name+"_intermediate_size"] = 128
		config[name+"_norm_eps"] = 1e-5
		config[name+"_rope_theta"] = 10000
		p := name + "_model.layers.0."
		s.add(p+"input_layernorm.weight", 64)
		s.add(p+"post_attention_layernorm.weight", 64)
		for _, proj := range []string{"q", "k", "v", "o"} {
			s.add(p+"self_attn."+proj+"_proj.weight", 64, 64)
		}
		s.add(p+"mlp.gate_proj.weight", 128, 64)
		s.add(p+"mlp.up_proj.weight", 128, 64)
		s.add(p+"mlp.down_proj.weight", 64, 128)
	}
	s.add("text_model.embed_tokens.weight", 288, 64)
	s.add("text_model.norm.weight", 64)
	s.add("text_model.text_projection.weight", 64, 64)
	s.add("vision_model.patch_conv.weight", 64, 3, 14, 14)
	s.add("vision_model.patch_merger.merging_layer.weight", 64, 256)
	for _, name := range []string{"ln_pre", "pre_mm_projector_norm", "contrastive_pre_norm"} {
		s.add("vision_model."+name+".weight", 64)
	}
	s.add("vision_model.visual_projection.weight", 64, 64)
	const block = "temporal_encoder.blocks.0."
	for _, proj := range []string{"q", "k", "v", "out"} {
		s.affine(block+proj+"_proj", 64, 64)
	}
	s.affine(block+"norm1", 64)
	s.affine(block+"norm2", 64)
	s.affine(block+"mlp.c_fc", 128, 64)
	s.affine(block+"mlp.c_proj", 64, 128)
	s.affine("temporal_encoder.norm", 64)
	if err := write("config.json", config); err != nil {
		return err
	}
	if err := write("preprocessor_config.json", map[string]any{"size": 56, "transform": "keep_ratio", "use_cv2_resize": true}); err != nil {
		return err
	}
	if err := write("processor_config.json", map[string]any{"video_processor": map[string]any{"size": map[string]int{"longest_edge": 28}, "num_frames": 16}}); err != nil {
		return err
	}
	if err := writeTokenizer(write, []string{"<s>", "</s>"}); err != nil {
		return err
	}
	return s.save(dir, "model.safetensors")
}

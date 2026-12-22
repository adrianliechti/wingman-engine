package testmodel

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// Jina builds a two-layer ranking or multimodal embedding checkpoint.
// The latter includes separate text, audio and vision LoRA weights.
func Jina(dir string, omni bool) error {
	tokens := []string{"<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|embed_token|>", "<|rerank_token|>"}
	const text = `"head_dim":32,"num_key_value_heads":1,"vocab_size":288,"hidden_size":64,
		"intermediate_size":128,"num_attention_heads":2,"num_hidden_layers":2,
		"max_position_embeddings":131072,"rms_norm_eps":0.000001,"hidden_act":"silu"`
	cfg := `{"model_type":"qwen3","architectures":["JinaForRanking"],` + text + `,
	"rope_theta":1000000,"layer_types":["sliding_attention","full_attention"],"sliding_window":37}`
	base := "model."
	if omni {
		base = "language_model."
		tokens = append(tokens, "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>", "<|audio_start|>", "<|audio_pad|>", "<|audio_end|>")
		cfg = `{"model_type":"jina_embeddings_v5_omni","architectures":["JinaEmbeddingsV5OmniModel"],
		"text_config":{` + text + `,"rope_parameters":{"rope_theta":3500000,"rope_type":"default"}},
		"task_names":["retrieval","text-matching"],"special_token_ids":[262,263,268,269,270,271,272],
		"vision_start_token_id":262,"vision_end_token_id":263,"image_token_id":268,"video_token_id":269,
		"audio_start_token_id":270,"audio_token_id":271,"audio_end_token_id":272,
		"vision_config":{"depth":1,"hidden_size":16,"intermediate_size":32,"num_heads":2,"patch_size":2,"spatial_merge_size":2,"temporal_patch_size":2,"num_position_embeddings":16},
		"audio_config":{"d_model":32,"encoder_attention_heads":2,"encoder_ffn_dim":64,"encoder_layers":1,"n_window":8,"num_mel_bins":128}}`
	}
	if err := writeTokenizer(writeJSON(dir), tokens); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfg), 0600); err != nil {
		return err
	}
	s := newShard(123)
	s.add(base+"embed_tokens.weight", 288, 64)
	s.add(base+"norm.weight", 64)
	for i := range 2 {
		p := fmt.Sprintf("%slayers.%d.", base, i)
		s.add(p+"input_layernorm.weight", 64)
		s.add(p+"post_attention_layernorm.weight", 64)
		a := p + "self_attn."
		s.add(a+"q_norm.weight", 32)
		s.add(a+"k_norm.weight", 32)
		s.add(a+"q_proj.weight", 64, 64)
		s.add(a+"k_proj.weight", 32, 64)
		s.add(a+"v_proj.weight", 32, 64)
		s.add(a+"o_proj.weight", 64, 64)
		s.add(p+"mlp.gate_proj.weight", 128, 64)
		s.add(p+"mlp.up_proj.weight", 128, 64)
		s.add(p+"mlp.down_proj.weight", 64, 128)
	}
	if !omni {
		s.add("projector.0.weight", 32, 64)
		s.add("projector.2.weight", 32, 32)
	} else if err := omniTowers(s, dir); err != nil {
		return err
	}
	return s.save(dir, "model.safetensors")
}

func omniTowers(s *shard, dir string) error {
	s.affine("visual.patch_embed.proj", 16, 3, 2, 2, 2)
	s.add("visual.pos_embed.weight", 16, 16)
	const v = "visual.blocks.0."
	s.affine(v+"norm1", 16)
	s.affine(v+"norm2", 16)
	s.affine(v+"attn.qkv", 48, 16)
	s.affine(v+"attn.proj", 16, 16)
	s.affine(v+"mlp.linear_fc1", 32, 16)
	s.affine(v+"mlp.linear_fc2", 16, 32)
	s.affine("audio_tower.conv1", 32, 128, 3)
	s.affine("audio_tower.conv2", 32, 32, 3)
	s.affine("audio_tower.ln_post", 32)
	const a = "audio_tower.layers.0."
	s.affine(a+"self_attn_layer_norm", 32)
	s.affine(a+"final_layer_norm", 32)
	s.affine(a+"self_attn.q_proj", 32, 32)
	s.add(a+"self_attn.k_proj.weight", 32, 32)
	s.affine(a+"self_attn.v_proj", 32, 32)
	s.affine(a+"self_attn.out_proj", 32, 32)
	s.affine(a+"fc1", 64, 32)
	s.affine(a+"fc2", 32, 64)

	var layers []string
	for name, p := range s.fields {
		if len(p.Shape) == 2 && (strings.HasPrefix(name, v) || strings.HasPrefix(name, a) || strings.HasPrefix(name, "language_model.layers.")) {
			layers = append(layers, name)
		}
	}
	slices.Sort(layers)
	for i, task := range []string{"retrieval", "text-matching"} {
		key := strings.ReplaceAll(task, "-", "_")
		s.add("task_token_embeddings."+key, 7, 64)
		s.affine("audio_projectors."+key, 64, 32)
		s.affine("mergers."+key+".norm", 16)
		s.affine("mergers."+key+".linear_fc1", 64, 64)
		s.affine("mergers."+key+".linear_fc2", 64, 64)
		path := filepath.Join(dir, "adapters", task)
		if err := os.MkdirAll(path, 0700); err != nil {
			return err
		}
		if err := writeJSON(path)("adapter_config.json", map[string]any{"r": 8, "lora_alpha": 8, "peft_type": "LORA"}); err != nil {
			return err
		}
		adapter := newShard(uint64(21 + i))
		for _, name := range layers {
			p := "base_model.model." + strings.TrimSuffix(name, ".weight")
			shape := s.fields[name].Shape
			adapter.add(p+".lora_A.weight", 8, shape[1])
			adapter.add(p+".lora_B.weight", shape[0], 8)
		}
		if err := adapter.save(path, "adapter_model.safetensors"); err != nil {
			return err
		}
	}
	return nil
}

package testmodel

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
)

func voxtralTokenizer(dir string, audio any) error {
	special := map[int]string{1: "<s>", 2: "</s>", 24: "[AUDIO]", 25: "[BEGIN_AUDIO]", 32: "[STREAMING_PAD]", 33: "[STREAMING_WORD]", 35: "[REPEAT_AUDIO_TEXT]", 36: "[NEXT_AUDIO_TEXT]"}
	var ranks, controls []map[string]any
	for i := range 256 {
		str, ok := special[i]
		if !ok {
			str = fmt.Sprintf("<special_%d>", i)
		}
		controls = append(controls, map[string]any{"rank": i, "token_str": str})
		ranks = append(ranks, map[string]any{"rank": i, "token_bytes": []byte{byte(i)}})
	}
	return writeJSON(dir)("tekken.json", map[string]any{
		"config":         map[string]any{"version": "v7", "default_vocab_size": 512, "default_num_special_tokens": 256},
		"special_tokens": controls, "vocab": ranks, "audio": audio,
	})
}

func (s *shard) fillRow(name string, row int, value float32) {
	f := s.fields[name]
	for i := range f.Shape[1] {
		binary.LittleEndian.PutUint16(s.body[f.Offsets[0]+2*(row*f.Shape[1]+i):], uint16(math.Float32bits(value)>>16))
	}
}

// Realtime creates a small causal encoder and decoder with short KV rings.
// Favor one visible token so streaming tests can exercise early termination.
func Realtime(dir string) error {
	write := writeJSON(dir)
	s := newShard(175)
	tower := func(prefix, kind string, audio bool) map[string]any {
		c := map[string]any{
			"model_type": kind, "hidden_size": 64, "num_hidden_layers": 1, "head_dim": 32, "num_attention_heads": 4, "num_key_value_heads": 2,
			"intermediate_size": 128, "rms_norm_eps": 1e-5, "sliding_window": 16, "max_position_embeddings": 2048, "hidden_act": "silu",
			"rope_parameters": map[string]any{"rope_type": "default", "rope_theta": 1000000},
		}
		s.add(prefix+"norm.weight", 64)
		p := prefix + "layers.0."
		ln1, ln2 := "input_layernorm", "post_attention_layernorm"
		if audio {
			c["num_mel_bins"] = 128
			ln1, ln2 = "self_attn_layer_norm", "final_layer_norm"
			s.add(p+"self_attn.q_proj.bias", 128)
			s.add(p+"self_attn.v_proj.bias", 64)
			s.add(p+"self_attn.o_proj.bias", 64)
			s.add(p+"mlp.down_proj.bias", 64)
		} else {
			c["bos_token_id"], c["eos_token_id"], c["tie_word_embeddings"], c["vocab_size"] = 1, 2, true, 512
			s.add(p+"ada_rms_norm.linear1.weight", 32, 64)
			s.add(p+"ada_rms_norm.linear2.weight", 64, 32)
		}
		s.add(p+ln1+".weight", 64)
		s.add(p+ln2+".weight", 64)
		s.add(p+"self_attn.q_proj.weight", 128, 64)
		s.add(p+"self_attn.k_proj.weight", 64, 64)
		s.add(p+"self_attn.v_proj.weight", 64, 64)
		s.add(p+"self_attn.o_proj.weight", 64, 128)
		s.add(p+"mlp.gate_proj.weight", 128, 64)
		s.add(p+"mlp.up_proj.weight", 128, 64)
		s.add(p+"mlp.down_proj.weight", 64, 128)
		return c
	}
	err := write("config.json", map[string]any{
		"model_type": "voxtral_realtime", "audio_length_per_tok": 8, "downsample_factor": 4, "projector_hidden_act": "gelu",
		"audio_config": tower("audio_tower.", "voxtral_realtime_encoder", true),
		"text_config":  tower("language_model.model.", "voxtral_realtime_text", false),
	})
	if err != nil {
		return err
	}
	if err = write("processor_config.json", map[string]any{"feature_extractor": map[string]any{
		"sampling_rate": 16000, "hop_length": 160, "win_length": 400, "n_fft": 400, "feature_size": 128, "global_log_mel_max": 1.5,
	}}); err != nil {
		return err
	}
	if err = voxtralTokenizer(dir, map[string]any{"sampling_rate": 16000, "frame_rate": 12.5, "transcription_delay_ms": 480,
		"streaming_look_ahead_ms": 2.5, "streaming_look_back_ms": 52.5, "streaming_n_left_pad_tokens": 32, "transcription_format": "streaming",
	}); err != nil {
		return err
	}
	s.affine("audio_tower.embedder.conv1", 64, 128, 3)
	s.affine("audio_tower.embedder.conv2", 64, 64, 3)
	s.add("multi_modal_projector.linear_1.weight", 64, 256)
	s.add("multi_modal_projector.linear_2.weight", 64, 64)
	const embed = "language_model.model.embed_tokens.weight"
	s.add(embed, 512, 64)
	s.fillRow(embed, 32, 1)
	s.fillRow(embed, 256+'a', 2)
	return s.save(dir, "model.safetensors")
}

// VoxtralTTS supplies one small decoder block, the flow transformer and all
// four stages of the waveform decoder. Each voice is a single zip storage.
func VoxtralTTS(dir string) error {
	write := writeJSON(dir)
	s := newShard(117)
	const h, ff = 64, 128
	transformer := func(prefix string) map[string]any {
		s.add(prefix+"norm.weight", h)
		p := prefix + "layers.0."
		s.add(p+"attention_norm.weight", h)
		s.add(p+"ffn_norm.weight", h)
		s.add(p+"attention.wq.weight", 128, h)
		s.add(p+"attention.wk.weight", h, h)
		s.add(p+"attention.wv.weight", h, h)
		s.add(p+"attention.wo.weight", h, 128)
		s.add(p+"feed_forward.w1.weight", ff, h)
		s.add(p+"feed_forward.w2.weight", h, ff)
		s.add(p+"feed_forward.w3.weight", ff, h)
		return map[string]any{"dim": h, "n_layers": 1, "head_dim": 32, "hidden_dim": ff, "n_heads": 4, "n_kv_heads": 2, "rope_theta": 10000, "norm_eps": 1e-5}
	}
	c := transformer("")
	c["model_type"], c["causal"], c["vocab_size"], c["max_seq_len"] = "voxtral_tts", true, 512, 65536
	const flow = "acoustic_transformer."
	ac := transformer(flow)
	ac["input_dim"] = h
	voices := map[string]int{"casual_male": 0, "neutral_female": 1}
	c["multimodal"] = map[string]any{
		"bos_token_id": 1,
		"audio_model_args": map[string]any{
			"semantic_codebook_size": 128, "acoustic_codebook_size": 21, "n_acoustic_codebook": 36,
			"audio_encoding_args": map[string]any{"codebook_pattern": "parallel", "num_codebooks": 37, "sampling_rate": 24000, "frame_rate": 12.5},
			"audio_token_id":      24, "begin_audio_token_id": 25, "input_embedding_concat_type": "sum", "acoustic_transformer_args": ac,
		},
		"audio_tokenizer_args": map[string]any{
			"channels": 1, "sampling_rate": 24000, "pretransform_patch_size": 240, "patch_proj_kernel_size": 7, "semantic_codebook_size": 128,
			"semantic_dim": 32, "acoustic_codebook_size": 21, "acoustic_dim": 36, "conv_weight_norm": true, "causal": true,
			"attn_sliding_window_size": 16, "half_attn_window_upon_downsampling": true, "dim": h, "hidden_dim": ff, "head_dim": 32, "n_heads": 2,
			"n_kv_heads": 2, "qk_norm_eps": 1e-6, "qk_norm": true, "norm_eps": .01, "layer_scale": true, "decoder_transformer_lengths_str": "2,2,2,2",
			"decoder_convs_kernels_str": "3,4,4,4", "decoder_convs_strides_str": "1,2,2,2", "voice": voices,
		},
	}
	if err := write("params.json", c); err != nil {
		return err
	}
	if err := voxtralTokenizer(dir, map[string]any{"sampling_rate": 24000, "frame_rate": 12.5, "voice_num_audio_tokens": map[string]int{"casual_male": 3, "neutral_female": 3}}); err != nil {
		return err
	}
	s.add("mm_audio_embeddings.tok_embeddings.weight", 512, h)
	s.add("mm_audio_embeddings.audio_codebook_embeddings.embeddings.weight", 1024, h)
	s.add(flow+"semantic_codebook_output.weight", 256, h)
	s.fillRow(flow+"semantic_codebook_output.weight", 1, 0)
	s.add(flow+"llm_projection.weight", h, h)
	s.add(flow+"time_projection.weight", h, h)
	s.add(flow+"input_projection.weight", h, 36)
	s.add(flow+"acoustic_codebook_output.weight", 36, h)
	const prefix = "audio_tokenizer."
	s.add(prefix+"quantizer.semantic_codebook.cluster_usage", 128)
	s.add(prefix+"quantizer.semantic_codebook.embedding_sum", 128, 32)
	for i := range 4 {
		for j := range 2 {
			p := fmt.Sprintf("%sdecoder_blocks.%d.layers.%d.", prefix, 2*i+1, j)
			for _, name := range []string{"attention.q_norm.weight", "attention.k_norm.weight", "attention_norm.weight", "ffn_norm.weight", "attention_scale", "ffn_scale"} {
				s.add(p+name, h)
			}
			for _, name := range []string{"wq", "wk", "wv", "wo"} {
				s.add(p+"attention."+name+".weight", h, h)
			}
			s.add(p+"feed_forward.w1.weight", ff, h)
			s.add(p+"feed_forward.w2.weight", h, ff)
			s.add(p+"feed_forward.w3.weight", ff, h)
		}
	}
	for i := range 5 {
		in, out, size := h, h, 4
		name := fmt.Sprintf("decoder_blocks.%d", i*2)
		if i == 0 {
			in, size = 32+36, 3
		}
		if i == 4 {
			out, size, name = 240, 7, "output_proj"
		}
		p := prefix + name + ".conv.parametrizations.weight.original"
		s.add(p+"0", out, 1, 1)
		s.add(p+"1", out, in, size)
	}
	if err := s.save(dir, "consolidated.safetensors"); err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Join(dir, "voice_embedding"), 0700); err != nil {
		return err
	}
	for voice, id := range voices {
		var data bytes.Buffer
		z := zip.NewWriter(&data)
		entry, err := z.Create("voice_embed/data/0")
		if err != nil {
			return err
		}
		payload := make([]byte, 2*3*h)
		for i := range 3 * h {
			binary.LittleEndian.PutUint16(payload[2*i:], uint16(math.Float32bits(float32(math.Cos(float64(i+id))))>>16))
		}
		if _, err = entry.Write(payload); err != nil {
			return err
		}
		if err = z.Close(); err != nil {
			return err
		}
		if err = os.WriteFile(filepath.Join(dir, "voice_embedding", voice+".pt"), data.Bytes(), 0600); err != nil {
			return err
		}
	}
	return nil
}

package engine

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/gpu"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

// Build two tiny safetensors snapshots from the same independent expansion.
// One uses NVIDIA's split matrices. The other has the original dense or
// fused expert names, with every FP4 value expanded to FP32 in row order.
type modelOptShard struct {
	fields map[string]checkpoint.Tensor
	data   []byte
}

func (s *modelOptShard) add(name, dtype string, dims []int, data []byte) {
	if s.fields == nil {
		s.fields = make(map[string]checkpoint.Tensor)
	}
	start := len(s.data)
	s.data = append(s.data, data...)
	s.fields[name] = checkpoint.Tensor{DType: dtype, Shape: dims, Offsets: []int64{int64(start), int64(len(s.data))}}
}

func (s *modelOptShard) save(t *testing.T, dir string) {
	t.Helper()
	header, err := json.Marshal(s.fields)
	if err != nil {
		t.Fatal(err)
	}
	data := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
	data = append(data, header...)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), append(data, s.data...), 0600); err != nil {
		t.Fatal(err)
	}
}

func mockRecipe(qwen bool) map[string]any {
	fp4 := map[string]any{"num_bits": 4, "type": "float", "group_size": 16, "dynamic": false}
	fp8 := map[string]any{"num_bits": 8, "type": "float", "dynamic": false}
	group := map[string]any{"weights": fp4, "input_activations": fp4, "targets": []string{"Linear"}}
	groups := map[string]any{"group_0": group}
	recipe := map[string]any{"quant_method": "modelopt", "quant_algo": "NVFP4", "config_groups": groups}
	if !qwen {
		recipe["kv_cache_scheme"] = fp8
		return recipe
	}
	const table = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding"
	recipe["quant_algo"] = "MIXED_PRECISION"
	layers := map[string]any{table: map[string]any{"quant_algo": "FP8"}}
	var targets []string
	for i := range 2 {
		target := fmt.Sprintf("model.language_model.layers.%d.mlp.experts", i)
		layers[target] = map[string]any{"quant_algo": "NVFP4", "group_size": 16}
		targets = append(targets, target)
	}
	group["targets"] = targets
	groups["group_1"] = map[string]any{"weights": fp8, "input_activations": fp8, "targets": []string{table}}
	recipe["quantized_layers"] = layers
	return recipe
}

func modelOptPair(t *testing.T, kind string) (string, string) {
	t.Helper()
	qwen := kind == "qwen"
	src := t.TempDir()
	if qwen {
		if err := testmodel.MTP(src); err != nil {
			t.Fatal(err)
		}
	} else if err := testmodel.Gemma(src, kind == "moe", false); err != nil {
		t.Fatal(err)
	}
	s, err := checkpoint.Open(src)
	if err != nil {
		t.Fatal(err)
	}
	low, reference := t.TempDir(), t.TempDir()
	read := func(name string) []byte {
		data, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	for _, dir := range []string{low, reference} {
		for _, name := range []string{"config.json", "tokenizer.json"} {
			if err := os.WriteFile(filepath.Join(dir, name), read(filepath.Join(src, name)), 0600); err != nil {
				t.Fatal(err)
			}
		}
	}
	path := filepath.Join(low, "config.json")
	var cfg map[string]any
	if err := json.Unmarshal(read(path), &cfg); err != nil {
		t.Fatal(err)
	}
	cfg["quantization_config"] = mockRecipe(qwen)
	data, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	var nv, fp modelOptShard
	rng := rand.New(rand.NewPCG(21, 17))
	scalar := func(x float32) []byte { return binary.LittleEndian.AppendUint32(nil, math.Float32bits(x)) }
	projection := func(name string, rows, cols int, global float32) []byte {
		code, scale := make([]byte, rows*cols/2), make([]byte, rows*cols/16)
		values := [8]float32{0, .5, 1, 1.5, 2, 3, 4, 6}
		var raw []byte
		for i := range scale {
			scale[i] = byte(48 + 8*rng.IntN(3))
		}
		for i := range code {
			code[i] = byte(rng.Uint32())
			for _, b := range []byte{code[i] & 15, code[i] >> 4} {
				v := values[b&7] * global * float32(int(1)<<uint32((scale[i/8]-48)/8)) / 2
				if b >= 8 {
					v = -v
				}
				raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(v))
			}
		}
		nv.add(name+".weight", "U8", []int{rows, cols / 2}, code)
		nv.add(name+".weight_scale", "F8_E4M3", []int{rows, cols / 16}, scale)
		nv.add(name+".weight_scale_2", "F32", []int{}, scalar(global))
		nv.add(name+".input_scale", "F32", []int{}, scalar(global*2))
		return raw
	}
	files := map[string][]byte{}
	var names []string
	for name := range s.Tensors {
		names = append(names, name)
	}
	slices.Sort(names)
	for _, name := range names {
		w := s.Tensors[name]
		shape := w.Shape
		switch {
		case strings.HasPrefix(name, "model.language_model.") && strings.Contains(name, ".experts."):
			prefix, layer, _ := strings.Cut(name, ".experts.")
			names := []string{layer}
			if layer == "gate_up_proj" {
				names = []string{"gate_proj", "up_proj"}
			}
			var raw []byte
			for j := range shape[0] {
				for k, proj := range names {
					base := fmt.Sprintf("%s.experts.%d.%s", prefix, j, proj)
					raw = append(raw, projection(base, shape[1]/len(names), shape[2], float32(1+2*j+k)/512)...)
				}
			}
			fp.add(name, "F32", shape, raw)
		case kind == "dense" && strings.HasPrefix(name, "model.language_model.") && strings.Contains(name, ".mlp."):
			fp.add(name, "F32", shape, projection(strings.TrimSuffix(name, ".weight"), shape[0], shape[1], 1.0/128))
		case strings.Contains(name, ".ngram_embedding.shard_"):
			code := make([]byte, w.Size/2)
			var raw []byte
			for i := range code {
				code[i] = 56
				v := float32(.0625)
				if rng.IntN(2) == 0 {
					code[i] |= 128
					v = -v
				}
				raw = binary.LittleEndian.AppendUint16(raw, uint16(math.Float32bits(v)>>16))
			}
			nv.add(name, "F8_E4M3", shape, code)
			fp.add(name, "BF16", shape, raw)
		default:
			if files[w.File] == nil {
				files[w.File] = read(w.File)
			}
			raw := files[w.File][w.Offset:][:w.Size]
			nv.add(name, w.DType, shape, raw)
			fp.add(name, w.DType, shape, raw)
		}
	}
	if qwen {
		nv.add("model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight_scale", "F32", []int{1}, scalar(.0625))
	}
	nv.save(t, low)
	fp.save(t, reference)
	return low, reference
}

func TestModelOpt(t *testing.T) {
	checkModelOpt(t, "cpu")
}

func TestGPUModelOpt(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("set WINGMAN_TEST_GPU for native parity")
	}
	checkModelOpt(t, backend)
}

func checkModelOpt(t *testing.T, backend string) {
	t.Helper()
	for _, kind := range []string{"dense", "moe", "qwen"} {
		t.Run(kind, func(t *testing.T) {
			dir, raw := modelOptPair(t, kind)
			r, err := Inspect(dir)
			if err != nil || !r.Supported || !r.ModelOptNVFP4 || r.StoredWeightBytes == 0 || r.WeightBytes4 != 0 || r.WeightBytes8 != 0 || r.WeightBytes8Experts4 != 0 || (r.DiskEmbeddingBytes != 0) != (kind == "qwen") {
				t.Fatal(err, r)
			}
			ref, err := Open(raw, Options{})
			if err != nil {
				t.Fatal(err)
			}
			defer ref.Close()
			candidate, err := Open(dir, Options{Backend: backend, Bits: 4})
			if err != nil {
				t.Fatal(err)
			}
			defer candidate.Close()
			tolerance := 1e-3
			if backend == "cpu" {
				tolerance = 1e-7
			}
			checkDevice(t, candidate.run, ref.run, candidate.cfg, 4, tolerance, 32)
			if kind != "dense" && backend != "cpu" {
				checkModelOptOffload(t, dir, backend, kind == "qwen")
			}
			if kind == "qwen" && backend != "cpu" {
				e, err := Open(dir, Options{Backend: backend, MTP: true})
				if err != nil {
					t.Fatal(err)
				}
				defer e.Close()
				_, end, err := collect(e, Request{Prompt: "Predict", MaxTokens: 6})
				if err != nil || end.Speculation.Verifications == 0 {
					t.Fatal(end, err)
				}
			}
		})
	}
}

func checkModelOptOffload(t *testing.T, dir, backend string, mtp bool) {
	t.Helper()
	c, err := readConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	s, err := checkpoint.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	const limit = 128
	var target, reserved int64
	run := func(budget int64) ([]float32, ExpertCacheStats) {
		t.Helper()
		p, err := planModel(c, s, limit)
		if mtp && err == nil {
			p, err = c.Q4.PlanMTP(c.Config, s, limit)
		}
		if err != nil {
			t.Fatal(err)
		}
		if budget == 0 {
			for _, b := range p.Buffers {
				if !b.Expert {
					continue
				}
				if b.Packed != nil {
					target += int64(b.Packed.Size())
				} else {
					reserved += b.Tensor.Size
				}
			}
		}
		ex, err := newGPU(p, Options{Backend: backend, Context: limit, KVBits: 32, MTP: mtp, ExpertCacheBytes: budget})
		if err != nil {
			if budget != 0 && budget < target/int64(c.Layers)+reserved && strings.Contains(err.Error(), "at least") {
				return nil, ExpertCacheStats{}
			}
			t.Fatal(err)
		}
		defer ex.Close()
		ctx := context.Background()
		ids := make([]int, 90)
		for i := range ids {
			ids[i] = i + 1
		}
		var scores []float32
		for _, span := range [][2]int{{0, 81}, {81, 82}, {82, 83}, {83, 86}} {
			row, err := ex.Forward(ctx, ids[span[0]:span[1]], span[0])
			if err != nil {
				t.Fatal(err)
			}
			scores = append(scores, row...)
		}
		if mtp {
			pred := ex.(predictor)
			draft, err := pred.Propose(ctx, ids[:86], ids[86], 2)
			if err != nil {
				t.Fatal(err)
			}
			row, err := pred.Verify(ctx, append([]int{ids[86]}, draft...), 86)
			if err != nil {
				t.Fatal(err)
			}
			scores = append(scores, row...)
		}
		return scores, ex.(interface{ ExpertCache() *gpu.ExpertCounters }).ExpertCache().Snapshot()
	}
	want, base := run(0)
	budget := target/int64(c.Layers) + reserved
	if base.WeightBytes != target+reserved || base.DeviceBytes != base.WeightBytes || base.UploadBytes != 0 || budget >= base.WeightBytes {
		t.Fatalf("resident stats %+v, budget %d", base, budget)
	}
	got, stats := run(budget)
	if !slices.Equal(got, want) || stats.DeviceBytes != budget || stats.WeightBytes != base.WeightBytes || stats.UploadBytes == 0 || stats.Misses == 0 {
		t.Fatalf("NVFP4 cache parity %v, stats %+v, budget %d", slices.Equal(got, want), stats, budget)
	}
	if got, _ := run(budget - 1); got != nil {
		t.Fatal("accepted undersized NVFP4 expert cache")
	}
}

func TestModelOptScales(t *testing.T) {
	for _, kind := range []string{"dense", "moe", "qwen"} {
		t.Run(kind, func(t *testing.T) {
			dir, _ := modelOptPair(t, kind)
			c, err := readConfig(dir)
			if err != nil {
				t.Fatal(err)
			}
			s, err := checkpoint.Open(dir)
			if err != nil {
				t.Fatal(err)
			}
			var matrix string
			for name := range s.Tensors {
				if prefix, ok := strings.CutSuffix(name, ".input_scale"); ok {
					matrix = prefix
					break
				}
			}
			for _, suffix := range []string{".input_scale", ".weight_scale_2", ".weight_scale"} {
				key := matrix + suffix
				scale := s.Tensors[key]
				delete(s.Tensors, key)
				if _, err := planModel(c, s, 32); err == nil {
					t.Fatalf("accepted missing %s", key)
				}
				s.Tensors[key] = scale
				file, err := os.OpenFile(scale.File, os.O_RDWR, 0)
				if err != nil {
					t.Fatal(err)
				}
				// Inject a NaN block scale or a zero global/input scale.
				bad := []byte{0, 0, 0, 0}
				if scale.DType == "F8_E4M3" {
					bad = []byte{127}
				}
				saved := make([]byte, len(bad))
				if _, err := file.ReadAt(saved, scale.Offset); err != nil {
					t.Fatal(err)
				}
				if _, err := file.WriteAt(bad, scale.Offset); err != nil {
					t.Fatal(err)
				}
				if e, err := Open(dir, Options{}); err == nil {
					e.Close()
					t.Errorf("accepted invalid %s", key)
				} else if !strings.Contains(err.Error(), "NVFP4") {
					t.Fatal(err)
				}
				if _, err := file.WriteAt(saved, scale.Offset); err != nil {
					t.Fatal(err)
				}
				file.Close()
			}
		})
	}
}

func TestModelOptKVScheme(t *testing.T) {
	for _, kind := range []string{"dense", "moe", "qwen"} {
		t.Run(kind, func(t *testing.T) {
			dir, _ := modelOptPair(t, kind)
			path := filepath.Join(dir, "config.json")
			data, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			var cfg map[string]any
			if err := json.Unmarshal(data, &cfg); err != nil {
				t.Fatal(err)
			}
			recipe := cfg["quantization_config"].(map[string]any)
			var want []float32
			for _, tc := range []struct {
				scheme any
				valid  bool
			}{
				{nil, true}, {"NVFP4", true},
				{map[string]any{"type": "float", "num_bits": 8, "dynamic": false}, true},
				{"", false}, {"INT4", false}, {4, false}, {map[string]any{}, false},
				{map[string]any{"type": "float", "num_bits": 8, "dynamic": true}, false},
			} {
				recipe["kv_cache_scheme"] = tc.scheme
				data, err := json.Marshal(cfg)
				if err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(path, data, 0600); err != nil {
					t.Fatal(err)
				}
				e, err := Open(dir, Options{Bits: 4})
				if !tc.valid {
					if err == nil {
						e.Close()
						t.Errorf("accepted KV scheme %v", tc.scheme)
					}
					continue
				}
				if err != nil {
					t.Fatalf("scheme %v: %v", tc.scheme, err)
				}
				logits, err := e.fullLogits(context.Background(), []int{1, 12, 23}, 0)
				got := slices.Clone(logits)
				e.Close()
				if err != nil || len(got) == 0 {
					t.Fatalf("scheme %v: no logits: %v", tc.scheme, err)
				}
				if want != nil && !slices.Equal(got, want) {
					t.Errorf("KV metadata %v changed CPU logits", tc.scheme)
				}
				want = got
			}
		})
	}
}

func TestModelOptValidation(t *testing.T) {
	dir, _ := modelOptPair(t, "qwen")
	for _, opt := range []Options{{Bits: 8}, {ExpertBits: 4}, {ExpertGroupSize: 64}} {
		if _, err := Open(dir, opt); err == nil || !strings.Contains(err.Error(), "ModelOpt") {
			t.Fatal(opt, err)
		}
	}
	if _, err := Pack(context.Background(), dir, "", PackOptions{Bits: 4, DryRun: true}); err == nil {
		t.Fatal("accepted prequantized input")
	}
	path := filepath.Join(dir, "config.json")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, edit := range [][2]string{{"modelopt", "other"}, {"MIXED_PRECISION", "FP8"}, {`"group_size":16`, `"group_size":32`}, {"ngram_embedding", "other_table"}} {
		changed := strings.Replace(string(data), edit[0], edit[1], 1)
		if err := os.WriteFile(path, []byte(changed), 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := Open(dir, Options{}); err == nil {
			t.Errorf("accepted altered metadata %v", edit)
		}
	}
}

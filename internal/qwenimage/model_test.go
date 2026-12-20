package qwenimage

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"image"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

var turbo = []float64{1, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568}

func TestSchedule(t *testing.T) {
	m := Model{scheduler: scheduler{Class: "FlowMatchEulerDiscreteScheduler", Steps: 1000, Shift: 1}, sigmas: turbo}
	got, err := m.schedule(1024, 0)
	if err != nil || len(got) != 9 || got[8] != 0 {
		t.Fatal(got, err)
	}
	for i, s := range turbo {
		if got[i] != float32(s) {
			t.Fatalf("sigma %d = %v", i, got[i])
		}
	}
	if _, err := m.schedule(1024, 40); err == nil {
		t.Fatal("accepted altered Turbo schedule")
	}
	m.sigmas = nil
	if _, err := m.schedule(1024, 0); err == nil {
		t.Fatal("accepted missing Turbo schedule")
	}
	m.scheduler = scheduler{Class: "FlowMatchEulerDiscreteScheduler", Steps: 1000, Shift: 1, Dynamic: true, Kind: "exponential", BaseSize: 256, MaxSize: 8192, Base: .5, Max: .9, Terminal: .02}
	base, err := m.schedule(256, 0)
	if err != nil || len(base) != 41 || base[0] != 1 || base[39] != .02 || base[40] != 0 {
		t.Fatal(base, err)
	}
	large, err := m.schedule(8192, 40)
	if err != nil || large[20] <= base[20] {
		t.Fatal(large, err)
	}
}

func TestDecoderShortcut(t *testing.T) {
	x := features{[]float32{1, 2, 3, 4}, 1, 1}
	for _, temporal := range []bool{true, false} {
		y := features{make([]float32, 8), 2, 2}
		addShortcut(y, x, 2, temporal)
		want := []float32{1, 3, 1, 3, 2, 4, 2, 4}
		if temporal {
			want = []float32{2, 4, 2, 4, 2, 4, 2, 4}
		}
		if !slices.Equal(y.data, want) {
			t.Fatalf("temporal %v: %v", temporal, y.data)
		}
	}
}

// A small checkpoint exercises all three components, including the actual
// byte tokenizer, position encodings, cached prefix and four upsamplers.
func tiny(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	write := func(name string, data []byte) {
		path := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
	}
	meta := func(name string, v any) {
		data, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		write(name, data)
	}
	m := Model{
		text: textConfig{Type: "qwen3_vl_text", Vocab: 268, Hidden: 32, MLP: 64, Heads: 2, KVHeads: 1, Dim: 16, Layers: 1, Theta: 5e6, Epsilon: 1e-6},
		dit:  transformerConfig{Class: "QwenImage21Transformer2DModel", Context: 32, In: 64, Out: 64, Patch: 1, Heads: 1, Dim: 128, Layers: 2, MLP: 3, Axes: []int{16, 56, 56}, Causal: true, Epsilon: 1e-6},
		vae:  decoderConfig{Class: "AutoencoderKLQwenImage21", Base: 2, Mult: []int{1, 2, 4, 8, 8}, Residual: true, Blocks: 2, Out: 4, Spatial: 16, Temporal: []bool{false, true, true, true}, Channels: 64, Mean: make([]float32, 64), Std: make([]float32, 64)},
	}
	for i := range m.vae.Std {
		m.vae.Std[i] = 1
	}
	meta("model_index.json", map[string]any{"_class_name": Architecture, "sample_sigmas": turbo})
	meta("scheduler/scheduler_config.json", scheduler{Class: "FlowMatchEulerDiscreteScheduler", Steps: 1000, Shift: 1})
	meta("text_encoder/config.json", map[string]any{"text_config": m.text})
	meta("transformer/config.json", m.dit)
	meta("vae/config.json", m.vae)
	if err := testmodel.Write(filepath.Join(dir, "processor")); err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(11, 23))
	shard := func(name string, bind func(lookup)) {
		fields := map[string]any{}
		var payload []byte
		bind(func(key string, shape ...int) checkpoint.Visual {
			start, n := len(payload), 1
			for _, d := range shape {
				n *= d
			}
			for range n {
				v := float32(rng.NormFloat64() * .7 / math.Sqrt(float64(n/shape[0])))
				if strings.Contains(key, "norm") && !strings.HasPrefix(key, "norm_out.linear") {
					v = 1
				}
				payload = binary.LittleEndian.AppendUint32(payload, math.Float32bits(v))
			}
			fields[key] = map[string]any{"dtype": "F32", "shape": shape, "data_offsets": []int{start, len(payload)}}
			return checkpoint.Visual{}
		})
		header, err := json.Marshal(fields)
		if err != nil {
			t.Fatal(err)
		}
		buf := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
		write(name, append(append(buf, header...), payload...))
	}
	shard("text_encoder/model.safetensors", func(get lookup) {
		get("model.language_model.embed_tokens.weight", m.text.Vocab, m.text.Hidden)
		m.bindText(get)
	})
	shard("transformer/diffusion_pytorch_model.safetensors", m.bindTransformer)
	shard("vae/diffusion_pytorch_model.safetensors", m.bindDecoder)
	return dir
}

func TestGenerate(t *testing.T) {
	m, err := Open(tiny(t))
	if err != nil {
		t.Fatal(err)
	}
	if m.Shards != 3 || m.SourceBytes == 0 {
		t.Fatal("incomplete snapshot")
	}
	ids, drop, err := m.tokens("hello")
	if err != nil || !slices.Equal(ids[drop:], []int{256, 'u', 's', 'e', 'r', '\n', 266, 257, '\n', 256, 'a', 's', 's', 'i', 's', 't', 'a', 'n', 't', '\n'}) {
		t.Fatal(ids, drop, err)
	}
	run := func(prompt string, seed uint64) []byte {
		n := 0
		img, err := m.Generate(context.Background(), prompt, 64, 32, 0, seed, func(step, total int) {
			n++
			if step != n || total != 8 {
				t.Fatal(step, total)
			}
		})
		if err != nil {
			t.Fatal(err)
		}
		if n != 8 || img.Rect != image.Rect(0, 0, 64, 32) {
			t.Fatal(n, img.Rect)
		}
		return img.Pix
	}
	a := run("hello", 42)
	if !bytes.Equal(a, run("hello", 42)) {
		t.Fatal("not reproducible")
	}
	if bytes.Equal(a, run("hello", 43)) || bytes.Equal(a, run("cat", 42)) {
		t.Fatal("seed or prompt ignored")
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if _, err := m.Generate(ctx, "cat", 32, 32, 0, 0, func(int, int) { cancel() }); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	for _, arg := range [][3]int{{0, 32, 0}, {32, -1, 0}, {48, 64, 0}, {4096, 4096, 0}, {32, 32, 3}} {
		if _, err := m.Generate(context.Background(), "cat", arg[0], arg[1], arg[2], 0, nil); err == nil {
			t.Fatal(arg)
		}
	}
}

func TestBaseAndTiledDecode(t *testing.T) {
	dir := tiny(t)
	replace := func(name string, value any) {
		b, err := json.Marshal(value)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, name), b, 0600); err != nil {
			t.Fatal(err)
		}
	}
	replace("model_index.json", map[string]string{"_class_name": Architecture})
	replace("scheduler/scheduler_config.json", scheduler{Class: "FlowMatchEulerDiscreteScheduler", Steps: 1000, Shift: 1, Dynamic: true, Kind: "exponential", BaseSize: 256, MaxSize: 8192, Base: .5, Max: .9, Terminal: .02})
	m, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	img, err := m.Generate(context.Background(), "boat", 544, 32, 2, 12, nil)
	if err != nil {
		t.Fatal(err)
	}
	if img.Rect != image.Rect(0, 0, 544, 32) {
		t.Fatal(img.Rect)
	}
	for _, x := range []int{0, 447, 448, 511, 512, 543} {
		if bytes.Equal(img.Pix[x*4:][:4], []byte{0, 0, 0, 0}) {
			t.Fatalf("unwritten pixel at %d", x)
		}
	}

	// Header mismatches must fail before the first denoising step.
	m.dit.Heads++
	replace("transformer/config.json", m.dit)
	if _, err := Open(dir); err == nil || !strings.Contains(err.Error(), "txt_in.in_layer.weight") {
		t.Fatal(err)
	}
}

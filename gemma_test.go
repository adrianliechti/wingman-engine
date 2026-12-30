package engine

import (
	"context"
	"encoding/json"
	"image"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

func gemmaFixture(t *testing.T, moe, decision bool) string {
	t.Helper()
	dir := t.TempDir()
	if err := testmodel.Gemma(dir, moe, decision); err != nil {
		t.Fatal(err)
	}
	report, err := Inspect(dir)
	if err != nil || !report.Supported || report.Decisions != decision || report.Image == decision || report.Video == decision {
		t.Fatalf("inspect: %+v %v", report, err)
	}
	return dir
}

func TestGemma(t *testing.T) {
	for _, moe := range []bool{false, true} {
		dir := gemmaFixture(t, moe, false)
		opts := Options{CacheDir: "-", Bits: 4}
		if moe {
			opts.ExpertGroupSize = 64
		}
		e, err := Open(dir, opts)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(e.Close)
		if e.Task() != "generate" || e.cfg.Gemma.MoE != moe || !e.cfg.Gemma.Chat {
			t.Fatal(e.cfg)
		}
		if !e.isEnd(1, "<eos>") || !e.isEnd(106, "<turn|>") || !e.isEnd(50, "<|tool_response>") {
			t.Fatal("missing instruction model stop token")
		}
		// Include a merged space, byte fallback, and a literal control
		// string. User text cannot insert an additional turn boundary.
		s := " a こんにちは <turn|>🙂"
		ids, err := e.encode(Request{Prompt: s})
		if err != nil || len(ids) == 0 || ids[0] != 5 || slices.Contains(ids, 106) {
			t.Fatal(ids, err)
		}
		var text strings.Builder
		for _, id := range ids {
			text.WriteString(e.tok.Piece(id))
		}
		if text.String() != s {
			t.Fatalf("text %q != %q", text.String(), s)
		}
		req := Request{Messages: []Message{{Role: "user", Text: s}}}
		chat, err := e.encode(req)
		if err != nil || !slices.Equal(chat[:2], []int{2, 105}) || chat[len(chat)-1] != 101 {
			t.Fatal(chat, err)
		}
		// The same prompt evaluated as a batch and one token at a time
		// exercises the two CPU projection and expert implementations.
		ctx := context.Background()
		out, err := e.run.Forward(ctx, chat, 0)
		if err != nil {
			t.Fatal(err)
		}
		want := slices.Clone(out)
		for i := range chat {
			out, err = e.run.Forward(ctx, chat[i:i+1], i)
			if err != nil {
				t.Fatal(err)
			}
		}
		for i, x := range want {
			if !(math.Abs(float64(x-out[i])) < 1e-4) {
				t.Fatalf("MoE %t logit %d batch %v decode %v", moe, i, x, out[i])
			}
		}
		checkPrefix(t, e)
	}
}

func TestGemmaBase(t *testing.T) {
	dir := gemmaFixture(t, false, false)
	// Base snapshots specify EOS only inside text_config.
	path := filepath.Join(dir, "config.json")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]json.RawMessage
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatal(err)
	}
	delete(cfg, "eos_token_id")
	data, err = json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	e, err := Open(dir, Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	if e.cfg.Gemma.Chat || !e.isEnd(1, "<eos>") || e.isEnd(106, "<turn|>") || e.isEnd(50, "<|tool_response>") {
		t.Fatal("wrong base model stop tokens")
	}
	if ids, err := e.encode(Request{Prompt: " a"}); err != nil || !slices.Equal(ids, []int{2, 5}) {
		t.Fatalf("base model prompt: %v %v", ids, err)
	}
}

func TestGemmaVideoSampling(t *testing.T) {
	e, err := Open(gemmaFixture(t, false, false), Options{Context: 4096})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	frames := make([]image.Image, 67)
	for i := range frames {
		frames[i] = solidFrame(8, uint8(i))
	}
	var media mediaPrompt
	req := Request{Messages: []Message{{Role: "user", Parts: []Part{{Video: frames, FPS: 2}}}}}
	ids, err := e.encodePrompt(req, &media)
	if err != nil || len(media.spans) != 32 {
		t.Fatal(len(media.spans), err)
	}
	imageStart, _ := e.tok.SpecialToken("<|image>")
	video, _ := e.tok.SpecialToken("<|video|>")
	imageEnd, _ := e.tok.SpecialToken("<image|>")
	for i, span := range media.spans {
		index := i * len(frames) / 32
		if span.A != frames[index] || span.B != span.A || span.Width*span.Height != 64 {
			t.Fatalf("unexpected frame at %d", i)
		}
		// Each timestamp is followed by a separate bidirectional region.
		start := span.start
		if ids[start-1] != imageStart || ids[start] != video || ids[start+64] != imageEnd {
			t.Fatalf("unexpected delimiters at frame %d", i)
		}
	}
}

func TestGPUGemma(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("set WINGMAN_TEST_GPU for native parity")
	}
	checkGemmaDevice(t, backend)
}

func checkGemmaDevice(t *testing.T, backend string) {
	t.Helper()
	for _, moe := range []bool{false, true} {
		name := "dense"
		if moe {
			name = "moe"
		}
		t.Run(name, func(t *testing.T) {
			dir := gemmaFixture(t, moe, false)
			checkFixture(t, dir, backend, 1e-3, []int{0, 4, 8})
			if !moe {
				e, err := Open(dir, Options{Context: 512, CacheDir: "-"})
				if err != nil {
					t.Fatal(err)
				}
				defer e.Close()
				checkVisualPrompts(t, backend, e, dir)
			}
		})
	}
}

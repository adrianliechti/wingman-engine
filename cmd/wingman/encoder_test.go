package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"image"
	"image/png"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

func TestPNGPages(t *testing.T) {
	var pages bytes.Buffer
	for _, width := range []int{12, 24} {
		if err := png.Encode(&pages, image.NewRGBA(image.Rect(0, 0, width, 16))); err != nil {
			t.Fatal(err)
		}
	}
	read := func(n, limit, pixels int) ([]image.Image, error) {
		return readPNGs(bufio.NewReader(bytes.NewReader(pages.Bytes()[:n])), &pixels, limit)
	}
	const budget = (12 + 24) * 16
	n := pages.Len()
	got, err := read(n, 2, budget)
	if err != nil || len(got) != 2 || got[0].Bounds().Dx() != 12 || got[1].Bounds().Dx() != 24 {
		t.Fatalf("got %d pages: %v", len(got), err)
	}
	for _, tc := range [][3]int{{0, 2, budget}, {n - 1, 2, budget}, {n, 1, budget}, {n, 2, budget - 1}} {
		if _, err := read(tc[0], tc[1], tc[2]); err == nil {
			t.Errorf("accepted invalid page stream %v", tc)
		}
	}
}

func TestEmbeddingVideoFile(t *testing.T) {
	for _, name := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(name); err != nil {
			t.Skip("video test requires FFmpeg")
		}
	}
	ctx := context.Background()
	omni, clip := t.TempDir(), t.TempDir()
	if err := testmodel.Jina(omni, true); err != nil {
		t.Fatal(err)
	}
	if err := testmodel.Clipstral(clip); err != nil {
		t.Fatal(err)
	}
	open := func(dir string) *engine.Engine {
		m, err := engine.Open(dir, engine.Options{})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(m.Close)
		return m
	}
	jina, mistral := open(omni), open(clip)
	for _, count := range []int{1, 5, 67} {
		// Encode the frame index into the red channel of a lossless clip.
		raw := make([]byte, count*8*8*3)
		for i := 0; i < len(raw); i += 3 {
			raw[i] = byte(i / (8 * 8 * 3))
		}
		path := filepath.Join(t.TempDir(), "frame numbers.mkv")
		cmd := exec.CommandContext(ctx, "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
			"-s", "8x8", "-framerate", "5", "-i", "pipe:0", "-c:v", "ffv1", "-pix_fmt", "bgr0", path)
		cmd.Stdin = bytes.NewReader(raw)
		if output, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("%v: %s", err, output)
		}
		n := min(count, 32)
		budget := n * 8 * 8
		frames, err := readEmbeddingVideo(ctx, path, &budget, jina.VideoFrameIndices)
		if err != nil || len(frames) != n || budget != 0 {
			t.Fatalf("got %d frames, remaining budget %d: %v", len(frames), budget, err)
		}
		for i, frame := range frames {
			r, _, _, _ := frame.At(0, 0).RGBA()
			if want := i * (count - 1) / max(1, n-1); int(r>>8) != want {
				t.Errorf("frame %d came from index %d, want %d", i, r>>8, want)
			}
		}
		budget = min(count, 16) * 8 * 8
		frames, err = readEmbeddingVideo(ctx, path, &budget, mistral.VideoFrameIndices)
		if err != nil || len(frames) != 16 || budget != 0 {
			t.Fatalf("got %d Clipstral frames, remaining budget %d: %v", len(frames), budget, err)
		}
		if count == 5 {
			var out bytes.Buffer
			if err := runEncoder("embed", []string{"-input", "first", "-video", path, "-model", clip, "-input", "last"}, nil, &out); err != nil {
				t.Fatal(err)
			}
			var result engine.EmbedResult
			if err := json.Unmarshal(out.Bytes(), &result); err != nil || len(result.Embeddings) != 3 || len(result.Embeddings[1]) != 64 || result.InputTokens != 29 {
				t.Fatalf("Clipstral video: %d embeddings, %d tokens, %v", len(result.Embeddings), result.InputTokens, err)
			}
		}
		for i, frame := range frames {
			r, _, _, _ := frame.At(0, 0).RGBA()
			if want := (i*(count-1) + 7) / 15; int(r>>8) != want {
				t.Errorf("Clipstral frame %d came from index %d, want %d", i, r>>8, want)
			}
		}
	}
}

func TestJinaCommands(t *testing.T) {
	var output bytes.Buffer
	check := func(command string, args []string, stdin string, result any) {
		t.Helper()
		output.Reset()
		if err := runEncoder(command, args, strings.NewReader(stdin), &output); err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(output.Bytes(), result); err != nil {
			t.Fatal(err)
		}
	}
	embed, rank, decide := t.TempDir(), t.TempDir(), t.TempDir()
	if err := testmodel.Jina(embed, true); err != nil {
		t.Fatal(err)
	}
	if err := testmodel.Jina(rank, false); err != nil {
		t.Fatal(err)
	}
	if err := testmodel.Gemma(decide, true, true); err != nil {
		t.Fatal(err)
	}
	var vectors engine.EmbedResult
	args := []string{"-model", embed, "-input", "red", "-input", "blue", "-dimensions", "16", "-prompt-name", "query"}
	check("embed", args, "", &vectors)
	if len(vectors.Embeddings) != 2 || len(vectors.Embeddings[1]) != 16 {
		t.Fatal(vectors)
	}
	check("embed", append(args, "-fuse"), "", &vectors)
	if len(vectors.Embeddings) != 1 || len(vectors.Embeddings[0]) != 16 {
		t.Fatal(vectors)
	}
	var ranking engine.RerankResult
	check("rerank", []string{"-model", rank, "-query", "q", "-document", "a", "-document", "b", "-top-n", "1", "-return-embeddings"}, "", &ranking)
	if len(ranking.Results) != 1 || len(ranking.Results[0].Embedding) != 32 {
		t.Fatal(ranking)
	}
	const req = `{"state":"Done","questions":{"ok":{"type":"noul","instructions":"Is it complete?"}}}`
	path := filepath.Join(t.TempDir(), "input.json")
	if err := os.WriteFile(path, []byte(req), 0600); err != nil {
		t.Fatal(err)
	}
	for _, file := range []string{"-", path} {
		var result engine.DecisionResult
		check("decide", []string{"-model", decide, "-input", file, "-cache", "-"}, req, &result)
		if result.InputTokens == 0 || result.Answers["ok"].Noul == nil {
			t.Fatal(result)
		}
	}
}

func TestMissingJinaInputs(t *testing.T) {
	for _, cmd := range []string{"embed", "rerank", "decide"} {
		if err := runEncoder(cmd, nil, strings.NewReader("{}"), io.Discard); err == nil {
			t.Errorf("%s accepted missing input", cmd)
		}
	}
}

package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	"io"
	"math"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	engine "github.com/adrianliechti/wingman-engine"
)

func runEncoder(command string, args []string, stdin io.Reader, stdout io.Writer) error {
	defaults := map[string]string{"embed": "jina-embeddings-v5.1-omni-small", "rerank": "jina-reranker-v3.5", "decide": "jina-decision-v1"}
	f := flag.NewFlagSet(command, flag.ContinueOnError)
	dir := f.String("model", defaults[command], "snapshot name or directory")
	var opts engine.Options
	f.StringVar(&opts.Backend, "backend", "cpu", "cpu, metal or cuda")
	f.IntVar(&opts.Context, "context", 0, "maximum input tokens")
	if command != "decide" {
		f.IntVar(&opts.Bits, "bits", 0, "source weights only (0)")
	}
	var embed engine.EmbedRequest
	var fuse bool
	type videoFile struct {
		index int
		path  string
	}
	var videos []videoFile
	budget := 128 << 20
	var ranking engine.RerankRequest
	var decision engine.DecisionRequest
	var file string
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	switch command {
	case "embed":
		f.BoolVar(&fuse, "fuse", false, "Jina: embed all inputs in flag order as one vector")
		f.StringVar(&embed.Task, "task", "", "Jina task: retrieval (default), classification, clustering or text-matching")
		f.StringVar(&embed.PromptName, "prompt-name", "", "Jina prompt: query or document (default)")
		f.IntVar(&embed.Dimensions, "dimensions", 0, "number of embedding dimensions (default 1024)")
		for _, kind := range []string{"input", "image", "video", "audio", "pdf"} {
			f.Func(kind, "text (-input) or local media file, one vector per flag (repeatable)", func(value string) error {
				var in engine.EmbeddingInput
				switch kind {
				case "input":
					in.Text = value
				case "audio":
					samples, err := readAudio(ctx, value)
					if err != nil {
						return err
					}
					in.Audio = samples
				case "video":
					// The model flag may follow this file.
					videos = append(videos, videoFile{len(embed.Inputs), value})
				case "pdf":
					path, err := filepath.Abs(value)
					if err != nil {
						return err
					}
					pages, err := decodePNGs(ctx, &budget, 600, "pdftoppm", "-r", "150", "-png", path)
					if err != nil {
						return err
					}
					for _, page := range pages {
						in.Parts = append(in.Parts, engine.EmbeddingInput{Image: page})
					}
				default:
					p, err := (attachment{path: value}).read(ctx, &budget)
					if err != nil {
						return err
					}
					in.Image = p.Image
				}
				embed.Inputs = append(embed.Inputs, in)
				return nil
			})
		}
	case "rerank":
		f.StringVar(&ranking.Query, "query", "", "search query")
		f.StringVar(&ranking.Instruction, "instruction", "", "ranking instruction")
		f.Func("document", "candidate passage (repeatable)", func(s string) error {
			ranking.Documents = append(ranking.Documents, s)
			return nil
		})
		f.IntVar(&ranking.TopN, "top-n", 0, "number of results (default all)")
		f.BoolVar(&ranking.ReturnEmbeddings, "return-embeddings", false, "include passage embeddings")
	case "decide":
		f.StringVar(&file, "input", "-", "JSON state and questions, - reads stdin")
		f.IntVar(&opts.Bits, "bits", 4, "0 for source, 4 or 8 for packed weights")
		f.IntVar(&opts.ExpertBits, "expert-bits", 0, "routed expert bits (4 or 8, default inherits -bits)")
		f.IntVar(&opts.ExpertGroupSize, "expert-group-size", 0, "INT4 routed expert group size (32 or 64)")
		f.IntVar(&opts.KVBits, "kv-bits", 32, "KV cache precision (32, 8 or 4)")
		f.StringVar(&opts.CacheDir, "cache", "", "packed weight cache directory (- disables)")
	}
	if err := f.Parse(args); err != nil {
		return err
	}
	if f.NArg() != 0 {
		return fmt.Errorf("unexpected argument %q", f.Arg(0))
	}
	switch command {
	case "embed":
		if len(embed.Inputs) == 0 {
			return fmt.Errorf("provide at least one -input, -image, -video, -audio or -pdf")
		}
	case "rerank":
		if ranking.Query == "" || len(ranking.Documents) == 0 {
			return fmt.Errorf("provide -query and at least one -document")
		}
	case "decide":
		reader := stdin
		if file != "-" {
			r, err := os.Open(file)
			if err != nil {
				return err
			}
			defer r.Close()
			reader = r
		}
		raw, err := io.ReadAll(reader)
		if err != nil {
			return err
		}
		if err := json.Unmarshal(raw, &decision); err != nil {
			return fmt.Errorf("decode decision request: %w", err)
		}
	}
	m, err := engine.Open(*dir, opts)
	if err != nil {
		return err
	}
	defer m.Close()
	var result any
	switch command {
	case "embed":
		for _, video := range videos {
			frames, err := readEmbeddingVideo(ctx, video.path, &budget, m.VideoFrameIndices)
			if err != nil {
				return err
			}
			embed.Inputs[video.index].Video = frames
		}
		if fuse {
			var parts []engine.EmbeddingInput
			for _, in := range embed.Inputs {
				if in.Parts != nil {
					parts = append(parts, in.Parts...)
				} else {
					parts = append(parts, in)
				}
			}
			embed.Inputs = []engine.EmbeddingInput{{Parts: parts}}
		}
		result, err = m.Embed(ctx, embed)
	case "rerank":
		result, err = m.Rerank(ctx, ranking)
	case "decide":
		result, err = m.Decide(ctx, decision)
	}
	if err != nil {
		return err
	}
	return json.NewEncoder(stdout).Encode(result)
}

// Count decoded frames because container metadata may omit the count.
// Decode each selected frame once, even when a model repeats short clips.
func readEmbeddingVideo(ctx context.Context, path string, pixels *int, sample func(int) []int) ([]image.Image, error) {
	path, err := filepath.Abs(path)
	if err != nil {
		return nil, err
	}
	cmd := exec.CommandContext(ctx, "ffprobe", "-v", "error", "-protocol_whitelist", "file",
		"-select_streams", "v:0", "-count_frames", "-show_entries", "stream=nb_read_frames",
		"-of", "default=noprint_wrappers=1:nokey=1", path)
	raw, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("count video frames with ffprobe: %w", err)
	}
	n, err := strconv.Atoi(strings.TrimSpace(string(raw)))
	if err != nil || n < 1 {
		return nil, fmt.Errorf("no video frames in %s", path)
	}
	selected := sample(n)
	if len(selected) == 0 {
		return nil, fmt.Errorf("model does not support video embeddings")
	}
	unique := slices.Compact(slices.Clone(selected))
	filter := "scale='min(iw,2048)':'min(ih,2048)':force_original_aspect_ratio=decrease"
	if len(unique) < n {
		indices := make([]string, len(unique))
		for i, index := range unique {
			indices[i] = fmt.Sprintf("eq(n,%d)", index)
		}
		filter = "select='" + strings.Join(indices, "+") + "'," + filter
	}
	frames, err := decodeVideo(ctx, path, pixels, filter, len(unique))
	if err != nil {
		return nil, err
	}
	if len(frames) != len(unique) {
		return nil, fmt.Errorf("decoded %d of %d requested video frames", len(frames), len(unique))
	}
	if len(selected) > len(unique) {
		repeated := make([]image.Image, len(selected))
		j := 0
		for i, index := range selected {
			if index != unique[j] {
				j++
			}
			repeated[i] = frames[j]
		}
		return repeated, nil
	}
	return frames, nil
}

// Decode one extra sample to report an overlong clip without buffering
// the full soundtrack. File paths are absolute and network protocols off.
func readAudio(ctx context.Context, path string) ([]float32, error) {
	path, err := filepath.Abs(path)
	if err != nil {
		return nil, err
	}
	cmd := exec.CommandContext(ctx, "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-i", path,
		"-vn", "-ac", "1", "-ar", "16000", "-af", "aresample=16000,atrim=end_sample=480001", "-f", "f32le", "pipe:1")
	raw, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("decode audio with ffmpeg: %w", err)
	}
	if len(raw) == 0 || len(raw)%4 != 0 || len(raw) > 4*480000 {
		return nil, fmt.Errorf("provide a non-empty audio clip of up to 30 seconds")
	}
	samples := make([]float32, len(raw)/4)
	for i := range samples {
		samples[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return samples, nil
}

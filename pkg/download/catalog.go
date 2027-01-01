//go:build go1.25

// Package download installs the pinned Hugging Face snapshots supported by wingman-engine.
package download

import (
	"embed"
	"encoding/hex"
	"fmt"
	"io"
	"io/fs"
	"path"
	"path/filepath"
	"strings"
)

// The shell downloader reads the same manifests. Each starts with the
// repository and revision, followed by size, repository path and SHA-256.
//
//go:embed manifests/*.txt
var manifests embed.FS

type snapshot struct {
	repo, revision string
	files          []file
	size           int64
}

type file struct {
	path, name, sha string
	size            int64
}

func (s snapshot) id() string       { return path.Base(s.repo) }
func (s snapshot) staging() string  { return "." + s.id() + "-" + s.revision + ".partial" }
func (f file) pendingCache() string { return filepath.FromSlash(f.name) + ".from-cache" }

// Approximate minimum decoder bytes for the pinned releases. Use
// wingman inspect on the original snapshot when updating a pin. A new
// revision with the same name must never inherit an old measurement.
// These exclude context, vision, the predictor and temporary buffers.
var decoderSizes = map[string]int64{
	"24548b62aa021d562695c04aaf7758a1ea47990b": 14_360_572_024, // Gemma 4 26B base, same layout as instruction
	"5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89": 19_190_334_704, // Gemma 4 31B base, same layout as instruction
	"4d7ae4984b7db7de8f8457170b3f1a419ee76d52": 14_360_572_024, // Google Gemma 4 26B, INT4 groups of 64
	"842da3794eaa0b77d5f08bae87a17459d91ff475": 19_190_334_704, // Google Gemma 4 31B, INT4
	"c93e56b88723044caa5fb44d752795e41f7a0cc8": 20_162_564_608, // Qwen4, INT4 groups of 64
	"a19cfe00be84568a6867111c9a68c9c44fdcffe6": 17.64e9,        // NVIDIA Gemma 4 26B
	"4135a98a9b728a548947683219633b25682223ac": 31.48e9,        // NVIDIA Gemma 4 31B
	"00b1f612ea8c24739c2fc38d010d92ce54349e22": 23.77e9,        // NVIDIA Qwen4
	"5703cc202c340ac1bfcaa761345d5fd4cfc1d21c": 18.89e9,        // Inkling 2
	"8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07": 53.62e9,        // Mistral 5 Nano, INT8 dense layers
	"a40eef960bfbb0afd41ced4ba1fc168f46d968bf": 14_367_468_544, // Muse INT4
	"10be8b0abc62ea899ac715f7d9ad29517b203604": 15_673_099_536, // Muse NVFP4
	"906212586beb86beec4c089b5ddaa214bbcf8294": 14.4e9,         // Jina Decision, estimated from its Gemma 4 26B INT4 backbone
}

// The catalog identifies a task before any weights are installed. Once a
// folder exists, engine.Inspect determines its capabilities even if renamed.
func (s snapshot) task() string {
	switch id := s.id(); id {
	case "Voxtral-4B-TTS-2603":
		return "speech"
	case "Voxtral-Mini-4B-Realtime-2602", "whisper-large-v3-turbo":
		return "transcribe"
	case "Mistral-Multimodal-Embed-1B", "jina-embeddings-v5.1-omni-small":
		return "embed"
	case "jina-reranker-v3.5":
		return "rerank"
	case "jina-decision-v1":
		return "decide"
	default:
		if strings.HasPrefix(id, "Qwen-Image-") {
			return "image"
		}
		if strings.HasSuffix(id, "-assistant") {
			return "assistant"
		}
		return "generate"
	}
}

func (s snapshot) weightSizes() (base, gpu int64) {
	switch s.task() {
	case "generate", "decide":
		return decoderSizes[s.revision], 0
	}
	var diffusion int64
	for _, f := range s.files {
		if strings.HasSuffix(f.name, ".safetensors") {
			base += f.size
			if strings.HasPrefix(f.name, "transformer/") {
				diffusion += f.size
			}
		}
	}
	if diffusion > 0 {
		// Match local.Inspect. Only the diffusion matrices pack to INT4.
		gpu = base - diffusion + diffusion*5/16
	}
	return base, gpu
}

// Existing installs predate the download manager. Match the published tree
// by path and size without reading gigabytes of weights. Never follow links
// or offer to trash a directory containing unrelated files.
func (s snapshot) matches(dir string) bool {
	remaining := make(map[string]int64, len(s.files))
	for _, f := range s.files {
		remaining[f.name] = f.size
		for parent := path.Dir(f.name); parent != "."; parent = path.Dir(parent) {
			remaining[parent] = -1
		}
	}

	err := filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if p == dir && d.IsDir() {
			return nil
		}
		rel, err := filepath.Rel(dir, p)
		if err != nil {
			return err
		}
		name := filepath.ToSlash(rel)
		size, ok := remaining[name]
		if !ok {
			if d.Name() == ".DS_Store" && d.Type().IsRegular() {
				return nil
			}
			return fs.ErrInvalid
		}
		if size < 0 {
			if !d.IsDir() {
				return fs.ErrInvalid
			}
		} else {
			info, err := d.Info()
			if err != nil || !info.Mode().IsRegular() || info.Size() != size {
				return fs.ErrInvalid
			}
		}
		delete(remaining, name)
		return nil
	})
	return err == nil && len(remaining) == 0
}

func catalog() []snapshot {
	entries, err := manifests.ReadDir("manifests")
	if err != nil {
		panic(err)
	}
	var result []snapshot
	for _, entry := range entries {
		f, err := manifests.Open("manifests/" + entry.Name())
		if err != nil {
			panic(err)
		}
		s, err := parse(f)
		f.Close()
		if err != nil {
			panic(fmt.Errorf("%s: %w", entry.Name(), err))
		}
		result = append(result, s)
	}
	return result
}

func parse(r io.Reader) (snapshot, error) {
	var s snapshot
	if _, err := fmt.Fscan(r, &s.repo, &s.revision); err != nil {
		return s, err
	}
	for {
		var f file
		_, err := fmt.Fscan(r, &f.size, &f.path, &f.sha)
		if err == io.EOF {
			break
		}
		if err != nil {
			return s, err
		}
		if _, err := hex.DecodeString(f.sha); err != nil || len(f.sha) != 64 || f.size <= 0 {
			return s, fmt.Errorf("invalid manifest entry for %s", f.path)
		}
		// Only Qwen4's compatibility tokenizer moves to the root. Preserve
		// the Diffusers tree, Voxtral voice embeddings and Jina adapters.
		f.name = strings.TrimPrefix(f.path, "tokenizer-compat/")
		s.files = append(s.files, f)
		s.size += f.size
	}
	return s, nil
}

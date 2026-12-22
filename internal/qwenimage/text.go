package qwenimage

import (
	"fmt"
	"path/filepath"

	"github.com/adrianliechti/wingman-engine/internal/kernels/normalization"
	"github.com/adrianliechti/wingman-engine/internal/kernels/residual"
	"github.com/adrianliechti/wingman-engine/internal/tokenizer"
)

// Use the Qwen-Image system message for conditioning, then discard its rows
// before projecting the user and assistant tokens into the diffusion model.
func (m *Model) tokens(prompt string) ([]int, int, error) {
	tok, err := tokenizer.Load(filepath.Join(m.dir, "processor", "tokenizer.json"), m.text.Vocab)
	if err != nil {
		return nil, 0, err
	}
	start, okStart := tok.Added["<|im_start|>"]
	end, okEnd := tok.Added["<|im_end|>"]
	if !okStart || !okEnd {
		return nil, 0, fmt.Errorf("missing Qwen-Image chat delimiters")
	}
	ids := append([]int{start}, tok.Encode("system\nComprehend and analyze the provided prompt.")...)
	ids = append(ids, end)
	ids = append(ids, tok.Encode("\n")...)
	drop := len(ids)
	ids = append(ids, start)
	ids = append(ids, tok.Encode("user\n"+prompt)...)
	ids = append(ids, end)
	ids = append(ids, tok.Encode("\n")...)
	ids = append(ids, start)
	ids = append(ids, tok.Encode("assistant\n")...)
	if len(ids)-drop > 8192 {
		return nil, 0, fmt.Errorf("Qwen-Image prompt exceeds 8192 conditioning tokens")
	}
	return ids, drop, nil
}

func (w *workspace) encode(ids []int, drop int) []float32 {
	t := w.text
	x, err := w.embedding.ReadRows(ids)
	if err != nil {
		w.err = err
		return nil
	}
	rot := make([]rotation, len(ids)*t.Dim/2)
	for i := range ids {
		angles(rot[i*t.Dim/2:], t.Dim, i, t.Theta)
	}
	buf := make([]float32, len(x))
	for _, b := range w.language {
		normalization.Image(buf, x, w.read(b.inputNorm), t.Epsilon, false)
		y, _ := w.attention(b, buf, rot, kv{}, true, false)
		residual.GatedAdd(x, y, nil)
		normalization.Image(buf, x, w.read(b.postNorm), t.Epsilon, false)
		residual.GatedAdd(x, w.mlp(b, buf), nil)
		if w.err != nil {
			return nil
		}
	}
	// The reference captures the input of the final language-model norm.
	return x[drop*t.Hidden:]
}

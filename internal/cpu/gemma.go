package cpu

import (
	"context"
	"maps"
	"math"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/kernels/activation"
	"github.com/adrianliechti/wingman-engine/internal/kernels/attention"
	"github.com/adrianliechti/wingman-engine/internal/kernels/kv"
	"github.com/adrianliechti/wingman-engine/pkg/model/gemma"
)

// Run a Gemma or Voxtral prompt layer by layer. This amortizes weight unpacking over
// the prompt and materializes the K/V for an entire image before any of
// its patches attend to other patches in the same image.
type gemmaBatch struct {
	*Executor
	ctx             context.Context
	pitch           map[*graph.Buffer]int
	data            map[*graph.Buffer][]float32
	matrix, product []float32
}

func (b *Executor) batchedPrompt(ctx context.Context, ids []int, pos int, logits bool) ([]float32, error) {
	runner := *b
	runner.values = maps.Clone(b.values)
	g := gemmaBatch{Executor: &runner, ctx: ctx, pitch: b.p.Pitches(), data: map[*graph.Buffer][]float32{}}
	history, _ := b.p.PrefillPrefix(g.pitch)
	last := b.p.Steps[len(b.p.Steps)-1].Dst
	var rows []float32
	if b.p.AllRows {
		rows = make([]float32, 0, len(ids)*last.N)
	}
	for len(ids) > 0 {
		visual := b.mediaRows[pos] != nil
		n := min(gemma.MaxBatch, len(ids))
		for i := 1; i < n; i++ {
			if (b.mediaRows[pos+i] != nil) != visual {
				n = i
				break
			}
		}
		steps := b.p.Steps
		if !logits || n < len(ids) && !b.p.AllRows {
			steps = steps[:history]
		}
		if err := g.batch(ids[:n], pos, visual, steps); err != nil {
			return nil, err
		}
		if b.p.AllRows && logits {
			rows = append(rows, g.data[last]...)
		}
		ids, pos = ids[n:], pos+n
	}
	if b.p.AllRows {
		return rows, nil
	}
	return b.values[last], nil
}

func (g *gemmaBatch) matrixRows(b *graph.Buffer, rows int) []float32 {
	if g.pitch[b] == 0 {
		return g.values[b]
	}
	data := resizeFloats(g.data[b], rows*g.pitch[b])
	g.data[b] = data
	return data
}

func (g *gemmaBatch) batch(ids []int, pos int, visual bool, steps []graph.Step) error {
	n := len(ids)
	if g.p.Lexical != nil {
		if err := g.table.Fetch(g.matrixRows(g.p.Lexical, n), ids, pos); err != nil {
			return err
		}
	}
	for i := 0; i < len(steps); i++ {
		if err := g.ctx.Err(); err != nil {
			return err
		}
		op := steps[i]
		first := 0
		if i >= g.p.Output {
			first = n - 1
		}
		switch {
		case op.Kind == "project" && i < g.p.Output:
			if err := g.project(g.matrixRows(op.Dst, n), g.matrixRows(op.X, n), g.weights[op.W], 0, op.Groups); err != nil {
				return err
			}
			continue
		case op.Kind == "expert_in":
			if err := g.experts(op, steps[i+1], n); err != nil {
				return err
			}
			i++
			continue
		case op.Kind == "triplet":
			// Each acoustic flow step batches two independent sequences.
			q, k, v := g.matrixRows(op.Dst, n), g.matrixRows(op.Y, n), g.matrixRows(op.W, n)
			copy(q, g.matrixRows(op.X, n))
			stride := op.Groups * op.Width
			for j := 0; j < n; j += 3 {
				attention.Grouped(g.ctx, q[j*stride:][:3*stride], k[j*op.Stride:][:3*op.Stride], v[j*op.Stride:][:3*op.Stride], op.Groups, op.Stride/op.Width, op.Width, 0, op.QueryScale, false)
			}
			continue
		case op.Kind == "score":
			// Score, softmax and weighted sum share one bounded workspace.
			g.attention(op, steps[i+2], pos, n, visual)
			i += 2
			continue
		}
		// Reuse the scalar runner for inexpensive operations and the last
		// token's output head. Persistent slots keep their absolute pitch.
		for _, b := range []*graph.Buffer{op.Dst, op.X, op.Y} {
			if g.pitch[b] > 0 {
				g.matrixRows(b, n)
			}
		}
		for j := first; j < n; j++ {
			for _, b := range []*graph.Buffer{op.Dst, op.X, op.Y} {
				if d := g.pitch[b]; d > 0 {
					g.values[b] = g.data[b][j*d:][:d]
				}
			}
			if visual && op.Kind == "embed4" {
				copy(g.values[op.Dst], g.mediaRows[pos+j])
			} else {
				g.step(op, ids[j], pos+j)
			}
		}
	}
	return nil
}

// Expand one output tile at a time. Even the 31B feed-forward matrices
// use at most 32 MiB of unpacking scratch.
func (g *gemmaBatch) project(dst, x []float32, w *checkpoint.Weight, start, out int) error {
	in := w.Cols
	rows := len(x) / in
	if w.Native != nil {
		dense.Multiply(dst, x, w.Native[start*in:], rows, out, in)
		return nil
	}
	if g.p.DensePrompt && w.Bits == 0 && w.DType == "BF16" && dense.BF16Rows(dst, x, w.Data[2*start*in:], rows, out, in) {
		return nil
	}
	tile := min(out, max(1, (8<<20)/in))
	g.matrix = resizeFloats(g.matrix, tile*in)
	for offset := 0; offset < out; offset += tile {
		if err := g.ctx.Err(); err != nil {
			return err
		}
		n := min(tile, out-offset)
		dense.Parallel(n, in, func(i int) { w.Row(g.matrix[i*in:][:in], start+offset+i) })
		if n == out {
			dense.Multiply(dst, x, g.matrix, rows, n, in)
		} else {
			g.product = resizeFloats(g.product, rows*n)
			dense.Multiply(g.product, x, g.matrix, rows, n, in)
			for i := range rows {
				copy(dst[i*out+offset:][:n], g.product[i*n:])
			}
		}
	}
	return nil
}

func (g *gemmaBatch) experts(in, down graph.Step, rows int) error {
	h, m, k := in.Width, in.Stride, down.Aux
	gate, out := g.weights[in.W], g.weights[down.W]
	chosen := g.matrixRows(in.Y, rows)
	grouped := make([][]int, gate.Rows/(2*m))
	for slot := range rows * k {
		expert := int(chosen[2*slot])
		grouped[expert] = append(grouped[expert], slot)
	}
	x, dst := g.matrixRows(in.X, rows), g.matrixRows(down.Dst, rows)
	clear(dst)
	var input, both, hidden, result []float32
	for expert, slots := range grouped {
		n := len(slots)
		if n == 0 {
			continue
		}
		input = resizeFloats(input, n*h)
		both = resizeFloats(both, n*2*m)
		hidden = resizeFloats(hidden, n*m)
		result = resizeFloats(result, n*h)
		for i, j := range slots {
			copy(input[i*h:][:h], x[(j/k)*h:])
		}
		if err := g.project(both, input, gate, expert*2*m, 2*m); err != nil {
			return err
		}
		for i := range n {
			copy(hidden[i*m:][:m], both[i*2*m:])
		}
		activation.GELU(hidden, true)
		for i := range n {
			for j, v := range both[(i*2+1)*m:][:m] {
				hidden[i*m+j] *= v
			}
		}
		if err := g.project(result, hidden, out, expert*h, h); err != nil {
			return err
		}
		for i, slot := range slots {
			target := dst[(slot/k)*h:][:h]
			for j, v := range result[i*h:][:h] {
				target[j] += v * chosen[slot*2+1]
			}
		}
	}
	return nil
}

func (g *gemmaBatch) attention(score, mix graph.Step, pos, n int, visual bool) {
	d, heads, stride := score.Width, score.Groups, score.Stride
	first := 0
	if score.Window > 0 {
		first = max(0, pos+1-score.Window)
	}
	cache := func(op graph.Step) []float32 {
		raw := g.values[op.Y]
		if op.KVBits == 0 && (op.Slots == 0 || pos+n <= op.Slots) {
			return raw[first*stride : (pos+n)*stride]
		}
		buf := make([]float32, (pos+n-first)*stride)
		dense.Parallel(pos+n-first, stride, func(i int) {
			t := first + i
			if op.Slots > 0 {
				t %= op.Slots
			}
			row := buf[i*stride:][:stride]
			if op.KVBits == 0 {
				copy(row, raw[t*stride:])
				return
			}
			for j := range row {
				row[j] = kv.Value(raw, t*stride+j, op.KVBits)
			}
		})
		return buf
	}
	q := g.matrixRows(mix.Dst, n)
	copy(q, g.matrixRows(score.X, n))
	causal := !visual || !g.p.VisionAttention || score.Window == 0
	attention.Grouped(g.ctx, q, cache(score), cache(mix), heads, stride/d, d, score.Window, float32(1/math.Sqrt(float64(d))), causal)
}

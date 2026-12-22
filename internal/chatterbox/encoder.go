package chatterbox

import (
	"math"
	"slices"
	"strconv"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/kernels/attention"
)

// The S3 encoder starts at 25 Hz, looks ahead three codes and doubles
// the frame rate between its two stacks of relative-attention layers.
type encoder struct {
	embedding              param
	speaker, output        linear
	in, up                 linear
	inNorm, upNorm, final  norm
	look1, look2, upsample linear
	before, after          []encoderLayer
}

type encoderLayer struct {
	attn, ff         norm
	q, k, v, pos, o  linear
	u, b             param
	expand, contract linear
}

func (b *binder) encoder() encoder {
	const name = "flow.encoder."
	return encoder{
		embedding: b.Get("flow.input_embedding.weight", speechCodes, 512),
		speaker:   b.Linear("flow.spk_embed_affine_layer", 192, 80),
		output:    b.Linear("flow.encoder_proj", 512, 80),
		in:        b.Linear(name+"embed.out.0", 512, 512),
		inNorm:    b.Norm(name+"embed.out.1", 512),
		look1:     b.Conv(name+"pre_lookahead_layer.conv1", 512, 512, 4),
		look2:     b.Conv(name+"pre_lookahead_layer.conv2", 512, 512, 3),
		before:    b.encoderLayers(name+"encoders.", 6),
		upsample:  b.Conv(name+"up_layer.conv", 512, 512, 5),
		up:        b.Linear(name+"up_embed.out.0", 512, 512),
		upNorm:    b.Norm(name+"up_embed.out.1", 512),
		after:     b.encoderLayers(name+"up_encoders.", 4),
		final:     b.Norm(name+"after_norm", 512),
	}
}

func (b *binder) encoderLayers(prefix string, n int) []encoderLayer {
	stack := make([]encoderLayer, n)
	for i := range stack {
		name := prefix + strconv.Itoa(i) + "."
		a := name + "self_attn."
		stack[i] = encoderLayer{
			attn: b.Norm(name+"norm_mha", 512), ff: b.Norm(name+"norm_ff", 512),
			q: b.Linear(a+"linear_q", 512, 512), k: b.Linear(a+"linear_k", 512, 512),
			v: b.Linear(a+"linear_v", 512, 512), pos: b.Matrix(a+"linear_pos", 512, 512),
			o: b.Linear(a+"linear_out", 512, 512),
			u: b.Get(a+"pos_bias_u", 8, 64), b: b.Get(a+"pos_bias_v", 8, 64),
			expand:   b.Linear(name+"feed_forward.w_1", 512, 2048),
			contract: b.Linear(name+"feed_forward.w_2", 2048, 512),
		}
	}
	return stack
}

func positions(n int) []float32 {
	x := make([]float32, (2*n-1)*512)
	for j := 0; j < 512; j += 2 {
		f := float32(math.Exp(float64(float32(j) * float32(-math.Log(10000)/512))))
		for i := range n {
			s, c := math.Sincos(float64(float32(i) * f))
			left, right := (n-1-i)*512+j, (n-1+i)*512+j
			x[left], x[left+1] = float32(s), float32(c)
			x[right], x[right+1] = float32(-s), float32(c)
		}
	}
	return x
}

func (r *run) encode(v *voice, tokens []int) []float32 {
	e := r.enc
	ids := slices.Concat(v.codes, tokens)
	n := len(ids)
	embed := r.Read(e.embedding)
	if !r.OK() {
		return nil
	}
	x := make([]float32, n*512)
	for i, id := range ids {
		copy(x[i*512:][:512], embed[id*512:])
	}
	project := func(x []float32, p linear, n norm) []float32 {
		y := r.Norm(r.Linear(x, p), n, 1e-5)
		for i := range y {
			y[i] *= float32(math.Sqrt(512))
		}
		return y
	}
	x = project(x, e.in, e.inNorm)
	y := leaky(r.Conv(x, e.look1, 4, 0, 1, n), 0.01)
	audio.Add(x, r.Conv(y, e.look2, 3, 2, 1, n))
	r.encoderLayers(x, e.before)
	if !r.OK() {
		return nil
	}
	dup := make([]float32, n*2*512)
	for i := range 2 * n {
		copy(dup[i*512:][:512], x[(i/2)*512:])
	}
	x = r.Conv(dup, e.upsample, 5, 4, 1, 2*n)
	x = project(x, e.up, e.upNorm)
	r.encoderLayers(x, e.after)
	return r.Linear(r.Norm(x, e.final, 1e-5), e.output)
}

func (r *run) encoderLayers(x []float32, stack []encoderLayer) {
	if !r.OK() {
		return
	}
	pos := positions(len(x) / 512)
	for _, l := range stack {
		z := r.Norm(x, l.attn, 1e-12)
		q, k, v := r.Linear(z, l.q), r.Linear(z, l.k), r.Linear(z, l.v)
		p, u, b := r.Linear(pos, l.pos), r.Read(l.u), r.Read(l.b)
		if !r.OK() {
			return
		}
		if g, ok := r.Device.(Accelerator); ok {
			r.Err = g.RelativeAttention(q, k, v, p, u, b, 8)
		} else {
			attention.Relative(r.Ctx, q, k, v, p, u, b, 8, 64)
		}
		audio.Add(x, r.Linear(q, l.o))
		z = r.Norm(x, l.ff, 1e-12)
		audio.Add(x, r.Linear(silu(r.Linear(z, l.expand)), l.contract))
	}
}

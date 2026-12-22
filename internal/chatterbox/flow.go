package chatterbox

import (
	"math"
	"strconv"

	"github.com/adrianliechti/wingman-engine/internal/audio"
)

// S3Gen's distilled MeanFlow estimator uses two Euler intervals and a
// single resolution. The convolutions are causal, attention is global.
type estimator struct {
	time1, time2, mixer linear
	down, up            flowBlock
	mid                 [12]flowBlock
	final               causalBlock
	output              linear
}

type causalBlock struct {
	conv linear
	norm norm
}

type flowBlock struct {
	first, second causalBlock
	time, skip    linear
	transformer   [4]flowLayer
	post          linear
}

type flowLayer struct {
	attn, ff                     norm
	q, k, v, o, expand, contract linear
}

func (b *binder) estimator() estimator {
	const name = "flow.decoder.estimator."
	e := estimator{
		time1:  b.Linear(name+"time_mlp.linear_1", 320, 1024),
		time2:  b.Linear(name+"time_mlp.linear_2", 1024, 1024),
		mixer:  b.Matrix(name+"time_embed_mixer", 2048, 1024),
		down:   b.flowBlock(name+"down_blocks.0.", 320),
		up:     b.flowBlock(name+"up_blocks.0.", 512),
		final:  b.causalBlock(name+"final_block.", 256),
		output: b.Conv(name+"final_proj", 256, 80, 1),
	}
	for i := range e.mid {
		e.mid[i] = b.flowBlock(name+"mid_blocks."+strconv.Itoa(i)+".", 256)
	}
	return e
}

func (b *binder) causalBlock(name string, in int) causalBlock {
	return causalBlock{b.Conv(name+"block.0", in, 256, 3), b.Norm(name+"block.2", 256)}
}

func (b *binder) flowBlock(name string, in int) flowBlock {
	l := flowBlock{
		first:  b.causalBlock(name+"0.block1.", in),
		second: b.causalBlock(name+"0.block2.", 256),
		skip:   b.Conv(name+"0.res_conv", in, 256, 1),
		time:   b.Linear(name+"0.mlp.1", 1024, 256),
	}
	for i := range l.transformer {
		p := name + "1." + strconv.Itoa(i) + "."
		l.transformer[i] = flowLayer{
			attn: b.Norm(p+"norm1", 256), ff: b.Norm(p+"norm3", 256),
			q:        b.Matrix(p+"attn1.to_q", 256, 512),
			k:        b.Matrix(p+"attn1.to_k", 256, 512),
			v:        b.Matrix(p+"attn1.to_v", 256, 512),
			o:        b.Linear(p+"attn1.to_out.0", 512, 256),
			expand:   b.Linear(p+"ff.net.0.proj", 256, 1024),
			contract: b.Linear(p+"ff.net.2", 1024, 256),
		}
	}
	if in != 256 {
		l.post = b.Conv(name+"2", 256, 256, 3)
	}
	return l
}

func (r *run) mel(v *voice, tokens []int) []float32 {
	mu := r.encode(v, tokens)
	if !r.OK() {
		return nil
	}
	var sum float64
	for _, x := range v.embedding {
		sum += float64(x * x)
	}
	speaker := make([]float32, len(v.embedding))
	for i, x := range v.embedding {
		speaker[i] = x / float32(math.Max(math.Sqrt(sum), 1e-12))
	}
	spk := r.Linear(speaker, r.enc.speaker)
	x := make([]float32, len(mu))
	for i := range x {
		x[i] = float32(r.rng.NormFloat64())
	}
	for step := range 2 {
		dx := r.estimate(x, mu, spk, v.features, float32(step)*0.5)
		if !r.OK() {
			return nil
		}
		for i, v := range dx {
			x[i] += 0.5 * v
		}
	}
	return x[len(v.features):]
}

func (r *run) timeEmbedding(t float32) []float32 {
	x := make([]float32, 320)
	for i := range 160 {
		f := float32(math.Exp(float64(float32(i) * float32(-math.Log(10000)/159))))
		s, c := math.Sincos(float64(1000 * t * f))
		x[i], x[i+160] = float32(s), float32(c)
	}
	return r.Linear(silu(r.Linear(x, r.flow.time1)), r.flow.time2)
}

func (r *run) estimate(noise, mu, speaker, features []float32, t float32) []float32 {
	e := &r.flow
	time := append(r.timeEmbedding(t), r.timeEmbedding(t+0.5)...)
	emb := mish(r.Linear(time, e.mixer))
	if !r.OK() {
		return nil
	}
	n := len(noise) / 80
	x := make([]float32, n*320)
	for i := range n {
		row := x[i*320:][:320]
		copy(row[:80], noise[i*80:])
		copy(row[80:160], mu[i*80:])
		copy(row[160:240], speaker)
		if i*80 < len(features) {
			copy(row[240:], features[i*80:])
		}
	}
	skip := r.flowBlock(x, emb, &e.down)
	x = r.Conv(skip, e.down.post, 3, 2, 1, n)
	for i := range e.mid {
		x = r.flowBlock(x, emb, &e.mid[i])
		if !r.OK() {
			return nil
		}
	}
	both := make([]float32, n*512)
	for i := range n {
		copy(both[i*512:][:256], x[i*256:])
		copy(both[i*512+256:][:256], skip[i*256:])
	}
	x = r.flowBlock(both, emb, &e.up)
	x = r.Conv(x, e.up.post, 3, 2, 1, n)
	return r.Linear(r.causal(x, e.final), e.output)
}

func (r *run) causal(x []float32, l causalBlock) []float32 {
	y := r.Conv(x, l.conv, 3, 2, 1, len(x)/(l.conv.In/3))
	return mish(r.Norm(y, l.norm, 1e-5))
}

func (r *run) flowBlock(input, time []float32, l *flowBlock) []float32 {
	x := r.causal(input, l.first)
	audio.AddBias(x, r.Linear(time, l.time))
	x = r.causal(x, l.second)
	audio.Add(x, r.Linear(input, l.skip))
	for i := range l.transformer {
		if !r.OK() {
			return nil
		}
		a := &l.transformer[i]
		y := r.Norm(x, a.attn, 1e-5)
		q, k, v := r.Linear(y, a.q), r.Linear(y, a.k), r.Linear(y, a.v)
		r.Attend(q, k, v, 8, 64)
		audio.Add(x, r.Linear(q, a.o))
		audio.Add(x, r.GELU(r.Norm(x, a.ff, 1e-5), a.expand, a.contract))
	}
	return x
}

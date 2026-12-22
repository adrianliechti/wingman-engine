package chatterbox

import (
	"fmt"
	"math"
	"strconv"
	"sync"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/internal/kernels/activation"
	"github.com/adrianliechti/wingman-engine/internal/kernels/convolution"
)

// CAMPPlus produces the 192-dimensional speaker vector used by S3Gen.
// Its residual stem downsamples frequency only. The following temporal
// layers grow by 32 channels each, gated by local and global context.
type campPlus struct {
	first, last           spatial
	stem                  [4]struct{ a, b, skip spatial }
	tdnn, output          linear
	initial, final, stats batchNorm
	blocks                [3]struct {
		layers  []camLayer
		norm    batchNorm
		transit linear
	}
}

type batchNorm struct{ mean, variance, gain, bias param }
type spatial struct {
	weight           param
	norm             batchNorm
	in, size, stride int
}
type camLayer struct {
	input, hidden            batchNorm
	project, local, down, up linear
	dilation                 int
}

func (b *binder) campPlus() campPlus {
	const head = "speaker_encoder.head."
	const body = "speaker_encoder.xvector."
	bn := func(name string, width int, affine bool) batchNorm {
		p := batchNorm{mean: b.Get(name+".running_mean", width), variance: b.Get(name+".running_var", width)}
		if affine {
			p.gain, p.bias = b.Get(name+".weight", width), b.Get(name+".bias", width)
		}
		return p
	}
	conv2 := func(name, norm string, in, size, stride int) spatial {
		return spatial{b.Get(head+name+".weight", 32, in, size, size), bn(head+norm, 32, true), in, size, stride}
	}
	conv1 := func(name string, in, out, size int) linear {
		return linear{W: b.Get(body+name+".weight", out, in, size), In: in * size, Out: out}
	}
	nonlinear := func(name string, width int) batchNorm {
		return bn(body+name+".batchnorm", width, true)
	}
	p := campPlus{
		first: conv2("conv1", "bn1", 1, 3, 1), last: conv2("conv2", "bn2", 32, 3, 2),
		tdnn: conv1("tdnn.linear", 320, 128, 5), initial: nonlinear("tdnn.nonlinear", 128),
		final: nonlinear("out_nonlinear", 512), output: conv1("dense.linear", 1024, 192, 1),
		stats: bn(body+"dense.nonlinear.batchnorm", 192, false),
	}
	for i := range p.stem {
		name := fmt.Sprintf("layer%d.%d.", 1+i/2, i%2)
		stride := 2 - i%2
		l := &p.stem[i]
		l.a, l.b = conv2(name+"conv1", name+"bn1", 32, 3, stride), conv2(name+"conv2", name+"bn2", 32, 3, 1)
		if stride == 2 {
			l.skip = conv2(name+"shortcut.0", name+"shortcut.1", 32, 1, stride)
		}
	}
	width := 128
	for i, n := range []int{12, 24, 16} {
		l := &p.blocks[i]
		for j := range n {
			name := fmt.Sprintf("block%d.tdnnd%d.", i+1, j+1)
			l.layers = append(l.layers, camLayer{
				input: nonlinear(name+"nonlinear1", width), project: conv1(name+"linear1", width, 128, 1),
				hidden: nonlinear(name+"nonlinear2", 128), local: conv1(name+"cam_layer.linear_local", 128, 32, 3),
				down: b.Conv(body+name+"cam_layer.linear1", 128, 64, 1), up: b.Conv(body+name+"cam_layer.linear2", 64, 32, 1),
				dilation: min(2, i+1),
			})
			width += 32
		}
		name := "transit" + strconv.Itoa(i+1) + "."
		l.norm, l.transit = nonlinear(name+"nonlinear", width), conv1(name+"linear", width, width/2, 1)
		width /= 2
	}
	return p
}

var kaldiTables = sync.OnceValues(func() ([]float32, []float32) {
	// Kaldi's default 25 ms Povey window and 20 Hz lower cutoff.
	window := make([]float64, 400)
	for i := range window {
		window[i] = math.Pow(.5-.5*math.Cos(2*math.Pi*float64(i)/399), .85)
	}
	mel := func(hz float64) float64 { return 1127 * math.Log1p(hz/700) }
	step := (mel(8000) - mel(20)) / 81
	bank := make([]float32, 80*257)
	for i := range 80 {
		for j := range 257 {
			position := (mel(float64(j)*16000/512) - mel(20)) / step
			bank[i*257+j] = float32(max(0, 1-math.Abs(position-float64(i+1))))
		}
	}
	return audio.DFT(512, window), bank
})

func kaldiFeatures(x []float32) []float32 {
	dft, bank := kaldiTables()
	n := (len(x)-400)/160 + 1
	frames := make([]float32, n*400)
	for i := range n {
		frame := x[i*160:][:400]
		var mean float64
		for _, v := range frame {
			mean += float64(v)
		}
		dc := float32(mean / 400)
		prev := frame[0] - dc
		for j, v := range frame {
			frames[i*400+j] = v - dc - .97*prev
			prev = v - dc
		}
	}
	spec := audio.Power(frames, dft, 400)
	mel := make([]float32, n*80)
	dense.Multiply(mel, spec, bank, n, 80, 257)
	out := make([]float32, n*80)
	for f := range 80 {
		var sum float64
		for t := range n {
			log := math.Log(max(1.1920928955078125e-7, float64(mel[t*80+f])))
			sum += log
			out[f*n+t] = float32(log)
		}
		for t := range n {
			out[f*n+t] -= float32(sum / float64(n))
		}
	}
	return out
}

func (r *run) batchNormalize(x []float32, p batchNorm) []float32 {
	mean, variance, gain, bias := r.Read(p.mean), r.Read(p.variance), r.Read(p.gain), r.Read(p.bias)
	if !r.OK() {
		return nil
	}
	scale := make([]float32, len(mean))
	shift := make([]float32, len(mean))
	for c, v := range variance {
		scale[c] = 1 / float32(math.Sqrt(float64(v)+1e-5))
		if gain != nil {
			scale[c] *= gain[c]
			shift[c] = bias[c]
		}
		shift[c] -= mean[c] * scale[c]
	}
	for i := 0; i < len(x); i += len(mean) {
		for j, s := range scale {
			x[i+j] = x[i+j]*s + shift[j]
		}
	}
	return x
}

func (r *run) spatial(x []float32, n int, p spatial) []float32 {
	w := r.Read(p.weight)
	if !r.OK() {
		return nil
	}
	height := len(x) / n / p.in
	k := p.size * p.size * p.in
	out := make([]float32, height/p.stride*n*32)
	var patch []float32
	if p.size == 3 {
		w = convolution.Pack3x3(w, p.in, 32)
		patch = make([]float32, n*k)
	}
	for f := range height / p.stride {
		at := f * p.stride * n
		row := x[at*p.in:][:n*p.in]
		if p.size == 3 {
			convolution.Patches2D(patch, x, n, height, p.in, 1, at)
			row = patch
		}
		dense.Multiply(out[f*n*32:][:n*32], row, w, n, 32, k)
	}
	return r.batchNormalize(out, p.norm)
}

func (r *run) campHead(x []float32) []float32 {
	n := len(x) / 80
	x = leaky(r.spatial(x, n, r.camp.first), 0)
	for _, l := range r.camp.stem {
		z := leaky(r.spatial(x, n, l.a), 0)
		z = r.spatial(z, n, l.b)
		if l.skip.stride > 0 {
			x = r.spatial(x, n, l.skip)
		}
		audio.Add(z, x)
		x = leaky(z, 0)
	}
	x = leaky(r.spatial(x, n, r.camp.last), 0)
	if !r.OK() {
		return nil
	}
	out := make([]float32, n*320)
	for f := range 10 {
		for t := range n {
			for c := range 32 {
				out[t*320+c*10+f] = x[(f*n+t)*32+c]
			}
		}
	}
	return out
}

const segmentFrames = 100

// A segment has one gate even when the final segment is short.
func camContext(z []float32) []float32 {
	n := len(z) / 128
	segments := (n + segmentFrames - 1) / segmentFrames
	acc := make([]float32, segments*128)
	var total [128]float32
	for i := range n {
		for j, v := range z[i*128:][:128] {
			acc[i/segmentFrames*128+j] += v
			total[j] += v
		}
	}
	for i := range segments {
		count := min(segmentFrames, n-i*segmentFrames)
		for j, v := range total {
			k := i*128 + j
			acc[k] = acc[k]/float32(count) + v/float32(n)
		}
	}
	return acc
}

func (r *run) cam(x []float32, l camLayer) []float32 {
	n, width := len(x)/l.project.In, l.project.In
	z := leaky(r.batchNormalize(append([]float32(nil), x...), l.input), 0)
	z = leaky(r.batchNormalize(r.Linear(z, l.project), l.hidden), 0)
	local := r.DilatedConv(z, l.local, 3, l.dilation, 1, l.dilation, n)
	mask := r.Linear(leaky(r.Linear(camContext(z), l.down), 0), l.up)
	if !r.OK() {
		return nil
	}
	apply(mask, activation.Sigmoid)
	y := make([]float32, n*(width+32))
	for t := range n {
		row := y[t*(width+32):][:(width + 32)]
		copy(row, x[t*width:][:width])
		for j, v := range local[t*32:][:32] {
			row[width+j] = v * mask[t/segmentFrames*32+j]
		}
	}
	return y
}

func (r *run) xvector(samples []float32) []float32 {
	if !r.OK() {
		return nil
	}
	p := &r.camp
	x := r.campHead(kaldiFeatures(samples))
	n := (len(x)/320 + 1) / 2
	x = leaky(r.batchNormalize(r.Conv(x, p.tdnn, 5, 2, 2, n), p.initial), 0)
	for _, block := range p.blocks {
		for _, l := range block.layers {
			x = r.cam(x, l)
			if !r.OK() {
				return nil
			}
		}
		x = r.Linear(leaky(r.batchNormalize(x, block.norm), 0), block.transit)
	}
	x = leaky(r.batchNormalize(x, p.final), 0)
	if !r.OK() {
		return nil
	}
	stats := make([]float32, 1024)
	for j := range 512 {
		var sum, squares float64
		for t := range n {
			v := float64(x[t*512+j])
			sum += v
			squares += v * v
		}
		stats[j] = float32(sum / float64(n))
		stats[j+512] = float32(math.Sqrt(max(0, squares-sum*sum/float64(n)) / float64(n-1)))
	}
	return r.batchNormalize(r.Linear(stats, p.output), p.stats)
}

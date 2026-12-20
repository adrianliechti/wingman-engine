package qwenimage

import (
	"fmt"
	"image"
	"math"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/dense"
)

type convolution struct {
	weight, bias, gain checkpoint.Visual
	in, out, size      int
}

type resnet struct {
	conv1, conv2, shortcut convolution
}

type upBlock struct {
	layers   []resnet
	up       convolution
	temporal bool
}

type decoder struct {
	post, input, output convolution
	first, last         resnet
	attentionNorm       checkpoint.Visual
	qkv, proj           convolution
	blocks              []upBlock
}

func (get lookup) conv(p string, in, out, k int) convolution {
	return convolution{weight: get(p+".weight", out, in, k, k), bias: get(p+".bias", out), in: in, out: out, size: k}
}

func (get lookup) resnet(p string, in, out int) resnet {
	r := resnet{
		conv1: get.conv(p+"conv1", in, out, 3), conv2: get.conv(p+"conv2", out, out, 3),
	}
	r.conv1.gain = get(p+"norm1.gamma", in, 1, 1, 1)
	r.conv2.gain = get(p+"norm2.gamma", out, 1, 1, 1)
	if in != out {
		r.shortcut = get.conv(p+"conv_shortcut", in, out, 1)
	}
	return r
}

func (m *Model) bindDecoder(get lookup) {
	v := m.vae
	d := &m.decoder
	h := v.Base * v.Mult[len(v.Mult)-1]
	d.post = get.conv("post_quant_conv", v.Channels, v.Channels, 1)
	d.input = get.conv("decoder.conv_in", v.Channels, h, 3)
	d.first = get.resnet("decoder.mid_block.resnets.0.", h, h)
	d.last = get.resnet("decoder.mid_block.resnets.1.", h, h)
	const a = "decoder.mid_block.attentions.0."
	d.attentionNorm = get(a+"norm.gamma", h, 1, 1)
	d.qkv = get.conv(a+"to_qkv", h, h*3, 1)
	d.proj = get.conv(a+"proj", h, h, 1)
	for i := range v.Mult {
		p := fmt.Sprintf("decoder.up_blocks.%d.", i)
		out := v.Base * v.Mult[len(v.Mult)-1-i]
		var b upBlock
		for j := range v.Blocks + 1 {
			b.layers = append(b.layers, get.resnet(fmt.Sprintf("%sresnets.%d.", p, j), h, out))
			h = out
		}
		if i < len(v.Mult)-1 {
			b.up = get.conv(p+"upsampler.resample.1", h, h, 3)
			b.temporal = v.Temporal[len(v.Temporal)-1-i]
		}
		d.blocks = append(d.blocks, b)
	}
	d.output = get.conv("decoder.conv_out", h, v.Out, 3)
	d.output.gain = get("decoder.norm_out.gamma", h, 1, 1, 1)
}

// Feature maps use channels-last order, including the packed latent grid.
type features struct {
	data          []float32
	width, height int
}

// Convolve in small batches of pixels. Gather the 3x3 neighborhoods directly
// from the original feature map, folding in nearest-neighbor upsampling.
func (w *workspace) convolve(x features, c convolution, step int) features {
	if w.err != nil {
		return features{}
	}
	bias := slices.Clone(w.read(c.bias))
	if w.err != nil {
		return features{}
	}
	y := features{width: x.width * step, height: x.height * step}
	n := y.width * y.height
	y.data = make([]float32, n*c.out)
	if w.Device != nil {
		var gain []float32
		if c.gain.Count != 0 {
			gain = w.read(c.gain)
		}
		if w.err == nil {
			w.err = w.Device.Convolve(y.data, x.data, bias, gain, c.weight, x.width, x.height, c.in, c.out, c.size, step)
		}
		return y
	}
	if c.gain.Count != 0 {
		x = w.normalize(x, c.gain, true)
	}
	weight := w.read(c.weight)
	if w.err != nil {
		return features{}
	}
	k := c.size * c.size * c.in
	if c.size == 1 {
		dense.Multiply(y.data, x.data, weight, n, c.out, k)
	} else {
		// Convert the kernel from OIHW to OHWI once per convolution.
		packed := make([]float32, len(weight))
		dense.Parallel(c.out, k, func(o int) {
			for i := range c.in {
				for j, v := range weight[o*k+9*i:][:9] {
					packed[o*k+j*c.in+i] = v
				}
			}
		})
		const tile = 256
		patches := make([]float32, min(tile, n)*k)
		for start := 0; start < n; start += tile {
			if w.err = w.ctx.Err(); w.err != nil {
				return features{}
			}
			count := min(tile, n-start)
			for i := range count {
				px, py := (start+i)%y.width, (start+i)/y.width
				for j := range 9 {
					sx, sy := px+j%3-1, py+j/3-1
					dst := patches[i*k+j*c.in:][:c.in]
					if sx < 0 || sx >= y.width || sy < 0 || sy >= y.height {
						clear(dst)
					} else {
						copy(dst, x.data[((sy/step)*x.width+sx/step)*c.in:])
					}
				}
			}
			dense.Multiply(y.data[start*c.out:], patches, packed, count, c.out, k)
		}
	}
	dense.Parallel(n, c.out, func(i int) {
		row := y.data[i*c.out:][:c.out]
		for j, v := range bias {
			row[j] += v
		}
	})
	return y
}

func (w *workspace) normalize(x features, p checkpoint.Visual, activate bool) features {
	if w.err != nil {
		return features{}
	}
	y := features{make([]float32, len(x.data)), x.width, x.height}
	norm(y.data, x.data, w.read(p), 0, false)
	if activate {
		dense.Parallel(x.height, x.width*p.Count, func(i int) {
			stride := x.width * p.Count
			for j := i * stride; j < (i+1)*stride; j++ {
				y.data[j] = silu(y.data[j])
			}
		})
	}
	return y
}

func (w *workspace) resnet(x features, b resnet) features {
	y := w.convolve(x, b.conv1, 1)
	y = w.convolve(y, b.conv2, 1)
	if b.shortcut.size != 0 {
		x = w.convolve(x, b.shortcut, 1)
	}
	if w.err == nil {
		residual(y.data, x.data, nil)
	}
	return y
}

func (w *workspace) spatialAttention(x features) features {
	d := &w.decoder
	all := w.convolve(w.normalize(x, d.attentionNorm, false), d.qkv, 1)
	if w.err != nil {
		return features{}
	}
	n, h := x.width*x.height, d.qkv.in
	q, k, vt := make([]float32, n*h), make([]float32, n*h), make([]float32, n*h)
	for i := range n {
		row := all.data[i*3*h:]
		copy(q[i*h:][:h], row)
		copy(k[i*h:][:h], row[h:])
		for j, v := range row[2*h : 3*h] {
			vt[j*n+i] = v
		}
	}
	dense.Attention(w.ctx, q, k, vt, h, false)
	y := w.convolve(features{q, x.width, x.height}, d.proj, 1)
	residual(x.data, y.data, nil)
	return x
}

// The residual upsampler repeats channels, then rearranges them into a
// 2x2 grid. For temporal upsampling a single image keeps the last frame.
func addShortcut(y, x features, channels int, temporal bool) {
	in := len(x.data) / (x.width * x.height)
	frames := 1
	if temporal {
		frames = 2
	}
	factor := 4 * frames
	repeats := channels * factor / in
	dense.Parallel(y.height, y.width*channels, func(row int) {
		for col := range y.width {
			src := x.data[((row/2)*x.width+col/2)*in:]
			dst := y.data[(row*y.width+col)*channels:][:channels]
			sub := (frames-1)*4 + (row%2)*2 + col%2
			for i := range dst {
				dst[i] += src[(i*factor+sub)/repeats]
			}
		}
	})
}

func (w *workspace) decodeTile(x features) features {
	d := &w.decoder
	x = w.convolve(w.convolve(x, d.post, 1), d.input, 1)
	x = w.resnet(x, d.first)
	x = w.spatialAttention(x)
	x = w.resnet(x, d.last)
	for _, b := range d.blocks {
		skip := x
		for _, r := range b.layers {
			x = w.resnet(x, r)
		}
		if b.up.size != 0 {
			x = w.convolve(x, b.up, 2)
			if w.err != nil {
				return features{}
			}
			addShortcut(x, skip, b.up.out, b.temporal)
		}
	}
	return w.convolve(x, d.output, 1)
}

// Bound the decoder's high-resolution feature maps to 512 pixels per side.
// Blend the overlapping 64-pixel borders before clamping to straight RGBA.
func (w *workspace) decode(z []float32, width, height int) (*image.NRGBA, error) {
	const tile, overlap = 512 / scale, 64 / scale
	const stride = tile - overlap
	c := w.vae.Channels
	data := make([]float32, width*height*scale*scale*4)
	for top := 0; top < height; top += stride {
		for left := 0; left < width; left += stride {
			tw, th := min(tile, width-left), min(tile, height-top)
			part := make([]float32, tw*th*c)
			for y := range th {
				copy(part[y*tw*c:][:tw*c], z[((top+y)*width+left)*c:])
			}
			out := w.decodeTile(features{part, tw, th})
			if w.err != nil {
				return nil, w.err
			}
			for y := range out.height {
				for x := range out.width {
					alpha := float32(1)
					if top > 0 {
						alpha *= min(1, float32(y)/(overlap*scale))
					}
					if left > 0 {
						alpha *= min(1, float32(x)/(overlap*scale))
					}
					dst := data[((top*scale+y)*width*scale+left*scale+x)*4:][:4]
					for j, v := range out.data[(y*out.width+x)*4:][:4] {
						dst[j] += (v - dst[j]) * alpha
					}
				}
			}
			if left+tw == width {
				break
			}
		}
		if top+tile >= height {
			break
		}
	}
	img := image.NewNRGBA(image.Rect(0, 0, width*scale, height*scale))
	for i, v := range data {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("non-finite VAE output")
		}
		img.Pix[i] = uint8(min(255, max(0, (v+1)*127.5+0.5)))
	}
	return img, nil
}

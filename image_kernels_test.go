package engine

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/dense"
	"github.com/adrianliechti/wingman-engine/internal/gpu"
	"github.com/adrianliechti/wingman-engine/internal/qwenimage"
)

func TestGPUImageKernels(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("set WINGMAN_TEST_GPU for image kernel parity")
	}
	checkImageKernels(t, backend)
}

func checkImageKernels(t *testing.T, backend string) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	g, err := gpu.NewImageDevice(ctx, backend, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	rng := rand.New(rand.NewPCG(12, 34))
	values := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = rng.Float32() - .5
		}
		return x
	}
	check := func(got, want []float32) {
		t.Helper()
		for i, v := range want {
			if d := math.Abs(float64(got[i] - v)); !(d < 0.0003*(1+math.Abs(float64(v)))) {
				t.Fatalf("element %d got %g want %g", i, got[i], v)
			}
		}
	}
	dir := t.TempDir()
	param := func(name string, data []float32, shape ...int) checkpoint.Visual {
		t.Helper()
		path := filepath.Join(dir, name)
		var b []byte
		for _, v := range data {
			b = binary.LittleEndian.AppendUint32(b, math.Float32bits(v))
		}
		if err := os.WriteFile(path, b, 0600); err != nil {
			t.Fatal(err)
		}
		s := checkpoint.Snapshot{Tensors: map[string]checkpoint.Tensor{name: {File: path, Size: int64(len(b)), DType: "F32", Shape: shape}}}
		p, err := s.Visual(name, shape...)
		if err != nil {
			t.Fatal(err)
		}
		return p
	}
	t.Run("packed", func(t *testing.T) {
		// Project the identity to expose every dequantized entry, including
		// constants where the affine scale is zero and the second half of INT8 groups.
		const size = 256
		src, identity := values(size*size), make([]float32, size*size)
		for i := range size {
			identity[i*size+i] = 1
			src[i] = 0.25
		}
		p := param("packed", src, size, size)
		for _, bits := range []int{4, 8} {
			dev, err := gpu.NewImageDevice(ctx, backend, bits)
			if err != nil {
				t.Fatal(err)
			}
			dev.CacheWeights(true)
			got := make([]float32, len(src))
			for range 2 {
				if err := dev.Project(got, identity, p, size, size); err != nil {
					t.Fatal(err)
				}
			}
			dev.Close()
			var maxErr float64
			for i, w := range src {
				v := got[i%size*size+i/size]
				maxErr = max(maxErr, math.Abs(float64(w-v)))
			}
			bound := 0.04
			if bits == 8 {
				bound = 0.0025
			}
			if !(maxErr > bound/2 && maxErr < bound) {
				t.Fatalf("INT%d maximum error %g", bits, maxErr)
			}
		}
	})
	t.Run("resident", func(t *testing.T) {
		const h = 128
		n := 24
		if backend == "metal" || backend == "cuda" {
			n = 2056 // past both backends' token staging limits
		}
		id, ones := make([]float32, h*h), make([]float32, h)
		for i := range h {
			id[i*h+i], ones[i] = 1, 1
		}
		proj, gain := param("identity", id, h, h), param("gain", ones, h)
		layer := qwenimage.Layer{Q: proj, K: proj, V: proj, O: proj, Gate: proj, Up: proj, Down: proj,
			QNorm: gain, KNorm: gain, PrefixK: ones, PrefixV: make([]float32, h)}
		mod := make([]float32, 4*h)
		for i := range h {
			mod[i], mod[h+i], mod[2*h+i], mod[3*h+i] = 1, 0.25, 1, 0.5
		}
		// Rotate (+1,-1) by alternating quarter turns. The even
		// queries have one extra matching key with a zero value.
		x, rot, want := make([]float32, h*n), make([]float32, h*n), make([]float32, h*n)
		for i := range n {
			mix := 1.0
			if i%2 == 0 {
				mix = float64(n/2) / float64(n/2+1)
			}
			for j := range h {
				a := float64(1 - 2*(j%2))
				x[i*h+j] = float32(a)
				if j%2 != 0 {
					rot[i*h+j] = float32(1 - 2*(i%2))
				}
				want[i*h+j] = float32(a*(1+0.25*mix) + 0.5/(1+math.Exp(-a)))
			}
		}
		g.CacheWeights(true)
		defer g.CacheWeights(false)
		split := slices.Clone(x)
		run := func(x []float32, layers ...qwenimage.Layer) {
			if ok, err := g.Denoise(x, mod, rot, layers, 1e-6); err != nil || !ok {
				t.Fatalf("denoise %v %v", ok, err)
			}
		}
		run(split, layer)
		check(split, want)
		run(split, layer)
		run(x, layer, layer)
		check(x, split)
	})
	// Exercise partial query tiles, a clean prefix, grouped keys and the causal mask.
	for _, tc := range []struct {
		n, heads, kv, d, prefix int
		causal                  bool
	}{
		{17, 4, 2, 128, 0, true}, {41, 2, 2, 128, 7, false}, {11, 3, 3, 96, 0, false}, {1026, 1, 1, 4, 0, true},
		{24, 3, 3, 128, 7, false}, {32, 2, 2, 128, 0, false},
		// The head widths of the image encoders, with partial tiles.
		{131, 2, 2, 64, 0, false}, {97, 3, 3, 72, 0, false}, {65, 4, 2, 96, 0, false}, {70, 2, 2, 128, 0, false},
		{39, 2, 1, 72, 0, true}, {33, 2, 2, 40, 0, false},
	} {
		n, h, kh := tc.n, tc.d*tc.heads, tc.d*tc.kv
		q, k, v := values(n*h), values((n+tc.prefix)*kh), values((n+tc.prefix)*kh)
		want := make([]float32, len(q))
		for i := range n {
			keys := n + tc.prefix
			if tc.causal {
				keys = i + 1
			}
			for head := range tc.heads {
				off := i*h + head*tc.d
				row := want[off:][:tc.d]
				var sum float64
				for j := range keys {
					base := j*kh + (head/(tc.heads/tc.kv))*tc.d
					var dot float64
					for a := range tc.d {
						dot += float64(q[off+a] * k[base+a])
					}
					weight := math.Exp(dot / math.Sqrt(float64(tc.d)))
					for a := range row {
						row[a] += float32(weight) * v[base+a]
					}
					sum += weight
				}
				for a := range row {
					row[a] /= float32(sum)
				}
			}
		}
		p := tc.prefix * kh
		if err := g.Attention(q, k[p:], v[p:], k[:p], v[:p], tc.heads, tc.kv, tc.d, tc.causal); err != nil {
			t.Fatal(err)
		}
		check(q, want)
	}
	// Exercise matrix reuse, the fused gate and an output crossing 1,024 rows.
	// The device extends a hidden width of 80 to the next multiple of 64.
	const h, n = 32, 1031
	for _, m := range []int{64, 80} {
		x, a, b, c := values(n*h), values(m*h), values(m*h), values(h*m)
		gate, up, down := param(fmt.Sprint("gate", m), a, m, h), param(fmt.Sprint("up", m), b, m, h), param(fmt.Sprint("down", m), c, h, m)
		d, e := make([]float32, n*m), make([]float32, n*m)
		dense.Multiply(d, x, a, n, m, h)
		dense.Multiply(e, x, b, n, m, h)
		g.CacheWeights(true)
		y := make([]float32, n*m)
		if err := g.Project(y, x, gate, h, m); err != nil {
			t.Fatal(err)
		}
		check(y, d)
		for i, u := range d {
			d[i] = u * e[i] / (1 + float32(math.Exp(-float64(u))))
		}
		want := make([]float32, n*h)
		dense.Multiply(want, d, c, n, h, m)
		if err := g.Gated(y[:n*h], x, gate, up, down, h, m, false); err != nil {
			t.Fatal(err)
		}
		check(y[:n*h], want)
		g.CacheWeights(false)
		biasUp := values(m)
		for _, approx := range []bool{true, false} {
			for i := range d {
				v := float64(e[i] + biasUp[i%m])
				activation := math.Erf(v / math.Sqrt2)
				if approx {
					activation = math.Tanh(math.Sqrt(2/math.Pi) * (v + 0.044715*v*v*v))
				}
				d[i] = float32(0.5 * v * (1 + activation))
			}
			dense.Multiply(want, d, c, n, h, m)
			if err := g.GELU(y[:n*h], x, biasUp, up, down, h, m, approx); err != nil {
				t.Fatal(err)
			}
			check(y[:n*h], want)
		}
	}
	// Quantized encoder weights must not round the activations to FP16.
	for _, kind := range []string{"int4", "int8", "mxfp8", "nvfp4"} {
		const rows, cols, n = 512, 128, 70
		s := checkpoint.Snapshot{Tensors: map[string]checkpoint.Tensor{}}
		put := func(name, dtype string, width int, value func() uint16) {
			var b []byte
			for range rows * width {
				b = binary.LittleEndian.AppendUint16(b, value())
				if dtype != "F16" {
					b = b[:len(b)-1]
				}
			}
			path := filepath.Join(dir, kind+name)
			if err := os.WriteFile(path, b, 0600); err != nil {
				t.Fatal(err)
			}
			s.Tensors["q."+name] = checkpoint.Tensor{File: path, DType: dtype, Shape: []int{rows, width}, Size: int64(len(b))}
		}
		code := func() uint16 { return uint16(rng.IntN(256)) }
		scale := func() uint16 { return uint16(0x2000 + rng.IntN(0x400)) }
		switch kind {
		case "int4":
			put("weight_packed", "U8", cols/2, code)
			put("weight_scale", "F16", cols/32, scale)
			put("weight_min", "F16", cols/32, func() uint16 { return 0x8000 | 0xc00 + scale() })
		case "int8":
			put("weight", "I8", cols, code)
			put("weight_scale", "F16", cols/32, scale)
		case "mxfp8":
			put("weight", "F8_E4M3", cols, func() uint16 { return code() &^ 0x40 })
			put("weight_scale_inv", "U8", cols/32, func() uint16 { return uint16(125 + rng.IntN(3)) })
		case "nvfp4":
			put("weight", "U8", cols/2, code)
			put("weight_scale", "F8_E4M3", cols/16, func() uint16 { return uint16(0x38 + rng.IntN(16)) })
			path := filepath.Join(dir, "global")
			if err := os.WriteFile(path, binary.LittleEndian.AppendUint32(nil, math.Float32bits(0.0123)), 0600); err != nil {
				t.Fatal(err)
			}
			s.Tensors["q.weight_scale_2"] = checkpoint.Tensor{File: path, DType: "F32", Shape: []int{1}, Size: 4}
		}
		w, err := s.VisionMatrix("q", rows, cols)
		if err != nil {
			t.Fatal(kind, err)
		}
		data := make([]float32, w.Count)
		if err := w.Read(data, make([]byte, w.Bytes())); err != nil {
			t.Fatal(kind, err)
		}
		x, got, want := values(n*cols), make([]float32, n*rows), make([]float32, n*rows)
		dense.Multiply(want, x, data, n, rows, cols)
		if err := g.Project(got, x, w, cols, rows); err != nil {
			t.Fatal(kind, err)
		}
		var diff, norm float64
		for i, v := range want {
			d := float64(got[i] - v)
			diff += d * d
			norm += float64(v) * float64(v)
		}
		if e := math.Sqrt(diff / norm); !(e < 2e-5) {
			t.Fatalf("%s relative error %g", kind, e)
		}
	}
	// Compare against direct OIHW convolution, with and without RMSNorm
	// and SiLU. A second tile must preserve the absolute source coordinates.
	const width, height, in, out = 35, 31, 5, 3
	w := values(out * in * 9)
	conv := param("conv", w, out, in, 3, 3)
	src, bias := values(width*height*in), values(out)
	for _, step := range []int{1, 2} {
		var gain []float32
		source := slices.Clone(src)
		if step == 1 {
			gain = values(in)
			for i := range width * height {
				r := source[i*in:][:in]
				var sum float64
				for _, v := range r {
					sum += float64(v * v)
				}
				for j := range r {
					u := float64(r[j]*gain[j]) / math.Sqrt(sum/in)
					r[j] = float32(u / (1 + math.Exp(-u)))
				}
			}
		}
		ww, hh := width*step, height*step
		want := make([]float32, ww*hh*out)
		for i := range ww * hh {
			for o, val := range bias {
				for j := range 9 {
					px, py := i%ww+j%3-1, i/ww+j/3-1
					if px < 0 || py < 0 || px >= ww || py >= hh {
						continue
					}
					for k := range in {
						val += source[(py/step*width+px/step)*in+k] * w[(o*in+k)*9+j]
					}
				}
				want[i*out+o] = val
			}
		}
		got := make([]float32, len(want))
		if err := g.Convolve(got, src, bias, gain, conv, width, height, in, out, 3, step); err != nil {
			t.Fatal(err)
		}
		check(got, want)
	}
	square := param("square", values(h*h), h, h)
	cancel()
	if err := g.Project(make([]float32, h), values(h), square, h, h); err != context.Canceled {
		t.Fatal(err)
	}
}

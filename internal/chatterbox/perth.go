package chatterbox

import (
	"archive/zip"
	"fmt"
	"math"
	"math/bits"
	"math/cmplx"
	"os"
	"path/filepath"
	"strconv"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/dense"
)

// Resemble AI's implicit Perth encoder is distributed separately from
// the Hugging Face model. Only bind the seven encoder convolutions. The
// checkpoint's detector and optimizer state are not needed at inference.
const (
	perthFile = "perth_net_250000.pth.tar"
	perthSize = 37429684
	perthRate = 32000
	perthFFT  = 2048
	perthHop  = 320
	perthBins = 128
)

type watermarker [7]linear

func (m *Model) HasWatermark() bool { return m.perth != nil }

func (m *Model) loadPerth(dir string) error {
	const digest = "a15bce457ebc53ce5e6c9c3f11df78cf7ee2bf9cdab0a798902135b4c4027670"
	path := filepath.Join(dir, perthFile)
	f, z, err := openArchive(path, perthSize, digest)
	// A standalone Hugging Face snapshot has no Perth archive.
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return err
	}
	defer f.Close()
	entries := make(map[string]*zip.File)
	for _, e := range z.File {
		entries[e.Name] = e
	}
	s := &checkpoint.Snapshot{Tensors: map[string]checkpoint.Tensor{}}
	tensor := func(name string, id int, shape ...int) error {
		file := entries["archive/data/"+strconv.Itoa(id)]
		size := int64(4)
		for _, n := range shape {
			size *= int64(n)
		}
		if file == nil || file.Method != zip.Store || file.UncompressedSize64 != uint64(size) {
			return fmt.Errorf("invalid Perth tensor %s", name)
		}
		offset, err := file.DataOffset()
		if err != nil {
			return err
		}
		s.Tensors[name] = checkpoint.Tensor{File: path, DType: "F32", Shape: shape, Offset: offset, Size: size}
		return nil
	}
	b := audio.Binder{Snapshot: s}
	m.perth = new(watermarker)
	for i := range m.perth {
		name := strconv.Itoa(i)
		in, out, k := 256, 256, 7
		if i == 0 {
			in, k = perthBins, 1
		}
		if i == len(m.perth)-1 {
			out, k = perthBins, 1
		}
		if err := tensor(name+".weight", 2*i, out, in, k); err != nil {
			return err
		}
		if err := tensor(name+".bias", 2*i+1, out); err != nil {
			return err
		}
		m.perth[i] = b.Conv(name, in, out, k)
	}
	m.SourceBytes += perthSize
	m.Shards++
	m.Tensors += len(s.Tensors)
	return b.Err
}

var perthWindow, perthRoots = func() ([perthFFT]float64, [perthFFT / 2]complex128) {
	var w [perthFFT]float64
	var roots [perthFFT / 2]complex128
	for i := range w {
		angle := 2 * math.Pi * float64(i) / perthFFT
		w[i] = .5 - .5*math.Cos(angle)
		if i < len(roots) {
			roots[i] = cmplx.Rect(1, -angle)
		}
	}
	return w, roots
}()

// A fixed radix-2 transform keeps the working set per frame small.
func transform(x *[perthFFT]complex128) {
	for i := range x {
		j := int(bits.Reverse16(uint16(i)) >> 5)
		if i < j {
			x[i], x[j] = x[j], x[i]
		}
	}
	for half := 1; half < perthFFT; half *= 2 {
		step := perthFFT / (2 * half)
		for i := 0; i < perthFFT; i += 2 * half {
			for j := range half {
				u, v := x[i+j], x[i+j+half]*perthRoots[j*step]
				x[i+j], x[i+j+half] = u+v, u-v
			}
		}
	}
}

// Perth adds a learned residual to the normalized dB magnitudes of
// active frames below 2 kHz. Keep the original phase and higher bands.
func (r *run) watermark(wav []float32) []float32 {
	x := audio.Resample(wav, SampleRate, perthRate)
	n := 1 + len(x)/perthHop
	const bins = perthFFT/2 + 1
	spec := make([]complex64, n*bins)
	sub := make([]float32, n*perthBins)
	level := make([]float32, n)
	dense.Parallel(n, perthFFT*16, func(i int) {
		var frame [perthFFT]complex128
		for j, w := range perthWindow {
			t := i*perthHop + j - perthFFT/2
			if t < 0 {
				t = -t
			}
			if t >= len(x) {
				t = 2*len(x) - 2 - t
			}
			frame[j] = complex(float64(x[t])*w, 0)
		}
		transform(&frame)
		for j, v := range frame[:bins] {
			spec[i*bins+j] = complex64(v)
			m := float32((20*math.Log10(max(1e-9, cmplx.Abs(v))) + 180) / 195)
			level[i] += m
			if j < perthBins {
				sub[i*perthBins+j] = m
			}
		}
	})
	var peak float32
	for _, v := range level {
		peak = max(peak, v)
	}
	for i, l := range r.perth {
		k := l.In / (len(sub) / n)
		sub = r.Conv(sub, l, k, k/2, 1, n)
		if !r.OK() {
			return nil
		}
		if i < len(r.perth)-1 {
			leaky(sub, .01)
		}
	}
	// Conjugate the spectrum for the inverse transform. Overlap-add
	// with the synthesis window and divide by the sum of squared windows.
	y, norm := make([]float32, len(x)), make([]float32, len(x))
	for i := range n {
		if !r.OK() {
			return nil
		}
		var frame [perthFFT]complex128
		for j, value := range spec[i*bins:][:bins] {
			v := complex128(value)
			if j < perthBins && level[i] > .05*peak {
				scale := math.Pow(10, float64(sub[i*perthBins+j])*195/20)
				v *= complex(scale, 0)
			}
			frame[j] = cmplx.Conj(v)
			if j > 0 && j < perthFFT/2 {
				frame[perthFFT-j] = v
			}
		}
		transform(&frame)
		for j, w := range perthWindow {
			t := i*perthHop + j - perthFFT/2
			if t >= 0 && t < len(x) {
				y[t] += float32(w * real(frame[j]) / perthFFT)
				norm[t] += float32(w * w)
			}
		}
	}
	for i := range y {
		y[i] /= norm[i]
	}
	return audio.Resample(y, perthRate, SampleRate)
}

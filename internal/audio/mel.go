package audio

import (
	"math"
	"sync"

	"github.com/adrianliechti/wingman-engine/internal/dense"
)

const (
	SampleRate    = 16000
	WindowSamples = SampleRate * 30
	hop           = 160
	fftSize       = 400
	MelBins       = 128
)

// Slaney returns area-normalized triangular filters between 0 and 8 kHz.
func Slaney(rate, size, bins int) []float32 {
	points := make([]float64, bins+2)
	step := math.Log(6.4) / 27
	for i := range points {
		mel := float64(i) * (15 + math.Log(8)/step) / float64(bins+1)
		points[i] = mel * 200 / 3
		if mel > 15 {
			points[i] = 1000 * math.Exp((mel-15)*step)
		}
	}
	spectrum := size/2 + 1
	bank := make([]float32, bins*spectrum)
	for i := range bins {
		a, b, c := points[i], points[i+1], points[i+2]
		for j := range spectrum {
			f := float64(j*rate) / float64(size)
			bank[i*spectrum+j] = float32(2 * max(0, min((f-a)/(b-a), (c-f)/(c-b))) / (c - a))
		}
	}
	return bank
}

// DFT folds the window into the real and imaginary basis matrices.
// A short window implicitly zero pads each frame to the transform size.
func DFT(size int, window []float64) []float32 {
	bins := size/2 + 1
	width := len(window)
	matrix := make([]float32, bins*2*width)
	dense.Parallel(bins, width*16, func(i int) {
		for j, w := range window {
			a := 2 * math.Pi * float64(j) / float64(size)
			s, c := math.Sincos(a * float64(i))
			matrix[i*width+j], matrix[(i+bins)*width+j] = float32(w*c), float32(w*s)
		}
	})
	return matrix
}

func HannDFT(size int) []float32 {
	window := make([]float64, size)
	for i := range window {
		window[i] = 0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/float64(size))
	}
	return DFT(size, window)
}

// Power computes one power spectrum per frame.
func Power(x, dft []float32, width int) []float32 {
	if len(x) == 0 {
		return nil
	}
	n, bins := len(x)/width, len(dft)/width/2
	freq := make([]float32, n*2*bins)
	dense.Multiply(freq, x, dft, n, 2*bins, width)
	for i := range n {
		for j := range bins {
			re, im := freq[2*i*bins+j], freq[(2*i+1)*bins+j]
			freq[i*bins+j] = re*re + im*im
		}
	}
	return freq[:n*bins]
}

// ReflectedPower frames a signal with reflection at both ends. Window
// includes any right-hand silence that the model expects before reflection.
func ReflectedPower(samples, dft []float32, window, n, size, step, left int) []float32 {
	x := make([]float32, n*size)
	for i := range n {
		for j := range size {
			k := i*step + j - left
			if k < 0 {
				k = -k
			}
			if k >= window {
				k = 2*window - k - 2
			}
			if k >= 0 && k < len(samples) {
				x[i*size+j] = samples[k]
			}
		}
	}
	return Power(x, dft, size)
}

var WhisperDFT = sync.OnceValue(func() []float32 { return HannDFT(fftSize) })
var whisperBank = sync.OnceValue(func() []float32 { return Slaney(SampleRate, fftSize, MelBins) })

func Frames(samples int) int { return (samples + hop - 1) / hop }

// LogMel computes Whisper's 128 log-mel features. Jina trims the padded
// frames and Whisper retains them.
func LogMel(samples []float32, window, frames int) []float32 {
	peak := float32(1)
	for _, v := range samples {
		peak = max(peak, v, -v)
	}
	if peak > 1 {
		x := make([]float32, len(samples))
		for i, v := range samples {
			x[i] = v / peak
		}
		samples = x
	}
	// Only two windows past the last valid frame can affect the log floor.
	n := min(Frames(len(samples))+2, window/hop)
	power := ReflectedPower(samples, WhisperDFT(), window, n, fftSize, hop, fftSize/2)
	features := make([]float32, max(frames, n)*MelBins)
	if n > 0 {
		dense.Multiply(features, power, whisperBank(), n, MelBins, fftSize/2+1)
	}
	maximum := float32(-10)
	for i, v := range features {
		features[i] = float32(math.Log10(max(1e-10, float64(v))))
		maximum = max(maximum, features[i])
	}
	features = features[:frames*MelBins]
	for i, v := range features {
		features[i] = (max(maximum-8, v) + 4) / 4
	}
	return features
}

// StreamingMel takes continuous audio including the overlap on both sides
// of a block of 10 ms frames. Voxtral uses a fixed log-power ceiling, so a
// frame is independent of the loudest sample in the rest of the recording.
func StreamingMel(samples []float32, n int) []float32 {
	x := make([]float32, n*fftSize)
	for i := range n {
		copy(x[i*fftSize:][:fftSize], samples[i*hop:][:fftSize])
	}
	power := Power(x, WhisperDFT(), fftSize)
	mel := make([]float32, n*MelBins)
	dense.Multiply(mel, power, whisperBank(), n, MelBins, fftSize/2+1)
	for i, v := range mel {
		mel[i] = (max(-6.5, float32(math.Log10(max(1e-10, float64(v))))) + 4) / 4
	}
	return mel
}

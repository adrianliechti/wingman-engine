package audio

import "math"

// Resample converts mono audio with a windowed sinc low-pass filter.
// Cache one kernel per fractional delay (two for 24 kHz to 16 kHz).
func Resample(x []float32, from, to int) []float32 {
	if from == to {
		return x
	}
	if from == 24000 && (to == 16000 || to == 32000) || from == 32000 && to == 24000 {
		// Match the passband and Kaiser window of the HQ resampler
		// used for the voice encoder, T3 prompt and Perth watermark.
		return sinc(x, from, to, 96.83367736, 0.95687183, 13.0401227)
	}
	return sinc(x, from, to, 32, 0.955, 0)
}

// Prompt16k uses the six-lobe Hann kernel of S3Gen's reference resampler.
func Prompt16k(x []float32) []float32 {
	return sinc(x, 24000, 16000, 6/0.99, 0.99, 0)
}

func sinc(x []float32, from, to int, halfWidth, rolloff, beta float64) []float32 {
	ratio := float64(to) / float64(from)
	scale := min(1, ratio) * rolloff
	radius := halfWidth / min(1, ratio)
	width := int(math.Ceil(radius))
	// Use the exact rational phase for standard rates, and cap temporary
	// storage for unusual input rates with a long repetition period.
	a, b := from, to
	for b != 0 {
		a, b = b, a%b
	}
	num, den := int64(from/a), int64(to/a)
	phases := min(den, 1024)
	filters := make([][]float32, phases)
	out := make([]float32, (int64(len(x))*den+num-1)/num)
	for i := range out {
		t := int64(i) * num
		at, phase := int(t/den), (t%den)*phases/den
		filter := filters[phase]
		if filter == nil {
			filter = make([]float32, 2*width+1)
			for k := range filter {
				offset := float64(k-width) - float64(phase)/float64(phases)
				t := offset * scale
				if math.Abs(offset) > radius {
					continue
				}
				v := scale
				if t != 0 {
					v *= math.Sin(math.Pi*t) / (math.Pi * t)
				}
				z := offset / radius
				w := 0.5 + 0.5*math.Cos(math.Pi*z)
				if beta > 0 {
					w = i0(beta*math.Sqrt(1-z*z)) / i0(beta)
				}
				filter[k] = float32(w * v)
			}
			filters[phase] = filter
		}
		start := at - width
		lo, hi := max(0, -start), min(len(filter), len(x)-start)
		var sum float64
		for k, v := range filter[lo:hi] {
			sum += float64(v) * float64(x[start+lo+k])
		}
		out[i] = float32(sum)
	}
	return out
}

// Modified Bessel function for the Kaiser window.
func i0(v float64) float64 {
	sum, term := 1., 1.
	for k := 1.; k <= 40; k++ {
		term *= v * v / (4 * k * k)
		sum += term
		if term < sum*1e-15 {
			break
		}
	}
	return sum
}

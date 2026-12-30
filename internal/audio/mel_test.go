package audio

import (
	"math"
	"os"
	"slices"
	"testing"
)

func TestResample(t *testing.T) {
	for _, rate := range []int{8000, 16000, 22050, 24000, 32000, 44100, 48000, 48001} {
		x := make([]float32, rate/4)
		for i := range x {
			x[i] = float32(math.Cos(2 * math.Pi * 440 * float64(i) / float64(rate)))
		}
		y := Resample(x, rate, SampleRate)
		if len(y) != (len(x)*SampleRate+rate-1)/rate {
			t.Fatalf("length at %d Hz: %d", rate, len(y))
		}
		for i := 200; i < len(y)-200; i++ {
			want := math.Cos(2 * math.Pi * 440 * float64(i) / SampleRate)
			if !(math.Abs(float64(y[i])-want) < .001) {
				t.Fatalf("%d Hz sample %d: got %f want %f", rate, i, y[i], want)
			}
		}
	}
	// Energy above the target Nyquist frequency must not alias into speech.
	x := make([]float32, 2400)
	for i := range x {
		x[i] = float32(math.Cos(2 * math.Pi * 10000 * float64(i) / 24000))
	}
	y := Resample(x, 24000, 16000)
	for _, v := range y[200 : len(y)-200] {
		if math.Abs(float64(v)) > 1e-4 {
			t.Fatalf("aliased tone: %f", v)
		}
	}
}

func TestLogMel(t *testing.T) {
	silence := LogMel(nil, WindowSamples, 3000)
	if len(silence) != 3000*MelBins || slices.Min(silence) != -1.5 || slices.Max(silence) != -1.5 {
		t.Fatal("Whisper silence floor")
	}
	x := make([]float32, 1601)
	for i := range x {
		x[i] = float32(math.Sin(2 * math.Pi * 1000 * float64(i) / SampleRate))
	}
	n := Frames(len(x))
	if n != 11 {
		t.Fatal(n)
	}
	short := LogMel(x, WindowSamples, n)
	full := LogMel(x, WindowSamples, 3000)
	if !slices.Equal(short, full[:len(short)]) {
		t.Fatal("trimmed Jina features differ from padded Whisper features")
	}
	row := full[4*MelBins:][:MelBins]
	peak := slices.Index(row, slices.Max(row))
	// Periodic Hann, reflect padding and Slaney filters from librosa.
	if peak != 42 || math.Abs(float64(row[peak])-1.6249611) > 1e-5 || math.Abs(float64(full[10])-.8873267) > 1e-5 ||
		math.Abs(float64(full[10*MelBins+4])-.8461302) > 1e-5 {
		t.Fatalf("unexpected peak %d %f", peak, slices.Max(row))
	}
	for i := range x {
		x[i] *= 2
	}
	if !slices.Equal(short, LogMel(x, WindowSamples, n)) {
		t.Fatal("peak normalization changed features")
	}
	if y := LogMel(x, len(x), len(x)/160); len(y) != 10*MelBins || slices.Equal(y, short[:len(y)]) {
		t.Fatal("expected reflection at the end of an unpadded clip")
	}
}

func TestStreamingMel(t *testing.T) {
	wav, err := os.ReadFile("../../testdata/speech.wav")
	if err != nil {
		t.Fatal(err)
	}
	samples, err := DecodeWAV(wav, SampleRate, 3*SampleRate)
	if err != nil {
		t.Fatal(err)
	}
	// 32 silent 80 ms frames, plus half a window before the first center.
	data := make([]float32, fftSize/2+32*8*hop)
	data = append(data, samples...)
	const frames = 480
	mel := StreamingMel(data, frames)
	// Values from the Voxtral Realtime feature extractor for speech.wav.
	for _, ref := range []struct {
		frame, bin int
		value      float64
	}{
		{0, 0, -.625}, {255, 40, -.625}, {277, 9, .31520313},
		{303, 30, -.1935184}, {345, 75, .12610215}, {415, 100, -.625},
	} {
		if got := float64(mel[ref.frame*MelBins+ref.bin]); !(math.Abs(got-ref.value) < .00002) {
			t.Errorf("frame %d bin %d got %.8f, want %.8f", ref.frame, ref.bin, got, ref.value)
		}
	}
	for i := 0; i < frames; i += 8 {
		block := StreamingMel(data[i*hop:i*hop+7*hop+fftSize], 8)
		for j, v := range block {
			if !(math.Abs(float64(v-mel[i*MelBins+j])) < .0001) {
				t.Fatalf("mel feature changed at frame %d bin %d", i+j/MelBins, j%MelBins)
			}
		}
	}
}

package chatterbox

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

func TestSpeechValidation(t *testing.T) {
	for _, q := range []Request{
		{}, {Input: " \n "}, {Input: "\xff"},
		{Input: "Hi", MaxTokens: -1}, {Input: "Hi", MaxTokens: MaxSpeechTokens + 1},
		{Input: "Hi", TopK: speechVocab + 1}, {Input: "Hi", TopP: math.NaN()},
		{Input: "Hi", Temperature: math.Inf(1)}, {Input: "Hi", Temperature: -.1},
		{Input: "Hi", RepetitionPenalty: -2},
		{Input: "Hi", Reference: make([]float32, 5*SampleRate)},
		{Input: "Hi", Reference: make([]float32, 6*SampleRate)},
		{Input: "Hi", Reference: append(make([]float32, 6*SampleRate), float32(math.NaN()))},
	} {
		if _, err := new(Model).Generate(context.Background(), q); !errors.Is(err, model.ErrInvalidRequest) {
			t.Errorf("invalid request: %v", err)
		}
	}
	q := Request{Input: "Hi", ModelSampling: true, Reference: make([]float32, 16*SampleRate)}
	q.Reference[1] = .5
	if err := q.validate(); err != nil || q.MaxTokens != 1000 || q.Temperature != .8 || q.TopK != 1000 || q.TopP != .95 ||
		q.RepetitionPenalty != 1.2 || len(q.Reference) != 15*SampleRate {
		t.Fatal("invalid defaults", err)
	}
	for s, want := range map[string]string{
		"  hello\tthere": "Hello there.", "hey [chuckle]…": "Hey [chuckle],",
		"“OK”—don’t!": "\"OK\"-don't!", "stop:  wait , please": "Stop, wait, please.",
		"[clear throat]  Ready?": "[clear throat] Ready?",
	} {
		if got := normalize(s); got != want {
			t.Errorf("normalize(%q)=%q, want %q", s, got, want)
		}
	}
}

func TestPassageEnd(t *testing.T) {
	pieces := []string{" word", ".", ",", "!\"", "[clear throat]", "suffix"}
	piece := func(id int) string { return pieces[id] }
	ids := make([]int, 100)
	check := func(ids []int, want int) {
		t.Helper()
		if got := passageEnd(ids, piece); got != want {
			t.Fatalf("passage ends after %d tokens, want %d", got, want)
		}
	}
	check(ids[:66], 66)
	check(ids, 72)
	check(ids[:76], 58) // leave a useful final phrase
	ids[49] = 2
	check(ids, 50)
	ids[37] = 1
	check(ids, 38)
	ids[64] = 3
	check(ids, 65)
	ids[65] = 4 // a tag attached to the preceding word
	check(ids, 38)
	check(slices.Repeat([]int{5}, 90), 90) // no safe word boundary
}

func TestSpeechSampling(t *testing.T) {
	r := run{rng: rand.New(rand.NewPCG(1, 2))}
	seen := []bool{true, false, false}
	for _, tc := range []struct {
		values []float32
		q      Request
		want   int
	}{
		{[]float32{6, 4, 1}, Request{RepetitionPenalty: 2}, 1},
		{[]float32{-2, -3, -4}, Request{RepetitionPenalty: 2}, 1},
		// The top-k and top-p filters precede the penalty.
		{[]float32{6, 4, 1}, Request{Temperature: .8, TopK: 1, TopP: 1, RepetitionPenalty: 2}, 0},
		{[]float32{6, 4, 1}, Request{Temperature: .8, TopK: 3, TopP: .2, RepetitionPenalty: 2}, 0},
		{[]float32{0, float32(math.NaN()), 1}, Request{}, -1},
	} {
		if got := r.sample(tc.values, seen, make([]int, 3), tc.q); got != tc.want {
			t.Fatalf("got %d, want %d", got, tc.want)
		}
	}
}

func TestTranspose(t *testing.T) {
	const in, out = 35, 39
	src := make([]float32, in*out)
	for i := range src {
		src[i] = float32(i) - .25
	}
	raw, err := binary.Append(nil, binary.LittleEndian, src)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "weight")
	if err := os.WriteFile(path, raw, 0600); err != nil {
		t.Fatal(err)
	}
	p := transposed{checkpoint.Tensor{File: path, Shape: []int{in, out}, DType: "F32", Size: int64(len(raw))}}
	w, err := p.Load()
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	buf := make([]byte, p.Size())
	if err := p.LoadInto(buf); err != nil {
		t.Fatal(err)
	}
	row := make([]float32, in)
	for i := range out {
		w.Row(row, i)
		for j, v := range row {
			if v != src[j*out+i] || math.Float32bits(v) != binary.LittleEndian.Uint32(buf[4*(i*in+j):]) {
				t.Fatalf("incorrect transpose at %d,%d", i, j)
			}
		}
	}
}

func TestReferenceStatistics(t *testing.T) {
	x := make([]float32, 103*128)
	for i := range x {
		x[i] = 2
		if i >= 100*128 {
			x[i] = 5
		}
	}
	c := camContext(x)
	global := float32(215.0 / 103)
	if len(c) != 2*128 || c[0] != global+2 || c[255] != global+5 {
		t.Fatal("incorrect context in partial last segment")
	}
	wav := make([]float32, 6*SampleRate)
	for i := range wav {
		wav[i] = float32(.25 * math.Sin(2*math.Pi*float64(i)*400/SampleRate))
	}
	y := normalizeLoudness(wav)
	for i := range wav {
		wav[i] *= .5
	}
	z := normalizeLoudness(wav)
	if !slices.Equal(y, z) || !(slices.Max(z) > .01) {
		t.Fatal("loudness normalization depends on input scale")
	}
}

func TestPerthTransform(t *testing.T) {
	var x [perthFFT]complex128
	x[7] = 1
	transform(&x)
	for i, v := range x {
		want := cmplx.Rect(1, -2*math.Pi*float64(7*i)/perthFFT)
		if cmplx.Abs(v-want) > 1e-12 {
			t.Fatalf("bin %d %v, want %v", i, v, want)
		}
	}
	transform(&x)
	if cmplx.Abs(x[perthFFT-7]-perthFFT) > 1e-8 {
		t.Fatal("inverse transform")
	}
}

func TestPinnedVoiceArchives(t *testing.T) {
	dir := t.TempDir()
	var m Model
	if err := m.loadPerth(dir); err != nil || m.HasWatermark() {
		t.Fatalf("plain HF directory: %v", err)
	}
	for _, name := range []string{"conds.pt", perthFile} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("bad archive"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := loadVoice(filepath.Join(dir, "conds.pt")); err == nil {
		t.Fatal("accepted damaged built-in voice")
	}
	if err := m.loadPerth(dir); err == nil {
		t.Fatal("accepted damaged Perth weights")
	}
}

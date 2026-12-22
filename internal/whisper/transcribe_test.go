package whisper

import (
	"context"
	"errors"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/cpu"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

func TestTranscribeValidationAndSilence(t *testing.T) {
	m := &Model{lang: map[string]int{"de": sot + 2}}
	m.Device = cpu.NewEncoderDevice(&m.Weights)
	defer m.Close()
	for _, q := range []Request{
		{}, {Language: "unknown", Audio: []float32{1}},
		{Audio: []float32{float32(math.NaN())}}, {Audio: []float32{float32(math.Inf(-1))}},
		{Prompt: "\xff", Audio: []float32{0}}, {Prompt: strings.Repeat("a", 128*Context), Audio: []float32{0}},
	} {
		if _, err := m.Transcribe(context.Background(), q); !errors.Is(err, model.ErrInvalidRequest) {
			t.Fatalf("invalid request: %v", err)
		}
	}
	q := Request{Audio: make([]float32, 31*audio.SampleRate), Language: " DE ", Timestamps: true}
	got, err := m.Transcribe(context.Background(), q)
	if err != nil || got.Text != "" || got.Language != "de" || got.Duration != 31 || len(got.Segments) != 0 {
		t.Fatalf("silent windows: %+v %v", got, err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := m.Transcribe(ctx, q); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

func TestTimestampRules(t *testing.T) {
	a, b := timeStart+10, timeStart+25
	for _, tc := range []struct{ ids, allow, deny []int }{
		{nil, []int{timeStart, timeStart + 50}, []int{0, eot, timeStart + 51}},
		{[]int{a}, []int{0, eot}, []int{a, b}},
		{[]int{a, 5}, []int{0, a + 1, b}, []int{timeStart, a}},
		{[]int{a, 5, b}, []int{eot, b}, []int{5, b - 1}},
		{[]int{a, 5, b, b}, []int{0, 5}, []int{b, b + 1}},
	} {
		x := make([]float32, vocab)
		x[0], x[eot] = 40, 40
		timestampRules(x, tc.ids, 50)
		for _, id := range tc.deny {
			if !math.IsInf(float64(x[id]), -1) {
				t.Errorf("%v: allowed %d", tc.ids, id)
			}
		}
		for _, id := range tc.allow {
			if math.IsInf(float64(x[id]), -1) {
				t.Errorf("%v: masked %d", tc.ids, id)
			}
		}
	}
	x := make([]float32, vocab)
	timestampRules(x, []int{a, 5}, 50)
	if !math.IsInf(float64(x[0]), -1) || x[a+1] != 0 {
		t.Fatal("failed to prefer collective timestamp probability")
	}
}

func TestNextToken(t *testing.T) {
	m := Model{first: []int{220, eot}, suppressed: []int{7}, maxInitial: 50}
	x := make([]float32, vocab)
	x[sot], x[transcribe], x[noSpeech], x[timeStart], x[7], x[220], x[eot], x[88] = 33, 32, 31, 30, 29, 28, 27, 26
	if id, p := m.next(slices.Clone(x), nil, false); id != 88 || p < .99 {
		t.Fatalf("unexpected first token %d %g", id, p)
	}
	if id, _ := m.next(slices.Clone(x), []int{88}, false); id != 220 {
		t.Fatalf("unexpected second token %d", id)
	}
	if id, _ := m.next(slices.Clone(x), nil, true); id != timeStart {
		t.Fatalf("unexpected initial timestamp %d", id)
	}
	x[2] = float32(math.NaN())
	if id, _ := m.next(x, nil, false); id != -1 {
		t.Fatal("nonfinite logits accepted")
	}
}

func TestSplitWindow(t *testing.T) {
	const n = audio.WindowSamples
	const a, b, c = timeStart, timeStart + 100, timeStart + 201
	for _, tc := range []struct {
		ids     []int
		more    bool
		advance int
		want    []span
	}{
		{nil, true, n, nil},
		{[]int{4, 5}, false, n, []span{{0, n, []int{4, 5}}}},
		{[]int{a, 1, b}, true, n, []span{{0, 32000, []int{1}}}},
		{[]int{a, 1, b, c}, true, 32000, []span{{0, 32000, []int{1}}}},
		{[]int{a, 1, 2, b, c, 3}, true, 32000, []span{{0, 32000, []int{1, 2}}}},
		{[]int{a, 1, 2, b, c, 3}, false, n, []span{{0, 32000, []int{1, 2}}, {201 * 320, n, []int{3}}}},
		{[]int{a, 1, a + 1, a + 1, 2}, true, n, []span{{0, 320, []int{1}}, {320, n, []int{2}}}},
	} {
		got, advance := splitWindow(tc.ids, n, tc.more)
		if advance != tc.advance || !slices.EqualFunc(got, tc.want, func(a, b span) bool { return a.from == b.from && a.to == b.to && slices.Equal(a.tokens, b.tokens) }) {
			t.Fatalf("%v: got %+v advance %d, want %+v advance %d", tc.ids, got, advance, tc.want, tc.advance)
		}
	}
	spans, advance := splitWindow([]int{a, 4, b}, 16001, false)
	if advance != 16001 || len(spans) != 1 || spans[0].to != advance {
		t.Fatal("timestamp past recording end")
	}
}

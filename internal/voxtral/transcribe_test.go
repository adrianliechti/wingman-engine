package voxtral

import (
	"context"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

type predictions struct {
	graph.Executor
	input             *rows
	batched, replayed bool
}

func (*predictions) Close() {}

func (p *predictions) Forward(_ context.Context, ids []int, pos int) ([]float32, error) {
	const vocab = 512
	out := make([]float32, len(ids)*vocab)
	for i := range ids {
		token := streamPad
		switch pos + i {
		case 44:
			token = 256 + 'a'
			p.batched = i > 0 && i+1 < len(ids)
		case 45:
			// The row after the pause must be recomputed with the
			// embedding of 'a' (2) instead of padding (1).
			token = 256 + 'x'
			if i == 0 && p.input.data[0] == 2 {
				p.replayed = true
				token = 256 + 'b'
			}
		case 46:
			token = 2
		}
		out[i*vocab+token] = 1
	}
	return out, nil
}

func TestSpeechResumesInsidePause(t *testing.T) {
	dir := t.TempDir()
	if err := testmodel.Realtime(dir); err != nil {
		t.Fatal(err)
	}
	m, err := OpenRealtime(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	run := &predictions{input: m.text.input}
	m.text.run = run
	s := stream{model: m, run: audio.Run{Ctx: context.Background()}, prefix: 39, next: 1}
	if err := s.decode(make([]float32, 64*m.text.input.width)); err != nil {
		t.Fatal(err)
	}
	if !run.batched || !run.replayed || s.pos != 47 || !s.stopped || s.output.text.String() != "ab" {
		t.Fatalf("batched %t, replayed %t, position %d, text %q", run.batched, run.replayed, s.pos, s.output.text.String())
	}
}

func TestTranscript(t *testing.T) {
	var deltas []string
	stream := transcript{emit: func(s string) bool {
		if !utf8.ValidString(s) || len(s) == 0 {
			t.Fatalf("invalid delta %q", s)
		}
		deltas = append(deltas, s)
		return true
	}}
	full := transcript{timestamps: true}
	for _, out := range []*transcript{&stream, &full} {
		out.append(" \t", false)
		out.append("  \xe4", false)
		out.append("\xb8", false)
		out.append("\xad  ", false)
		out.observed = .55
		out.boundary(.32)
		out.append("Z\xc3", false)
		out.append("\xbcrich\n", false)
		out.append("", true)
		out.observed = 1
		out.boundary(45)
	}
	const want = "中  Zürich"
	if strings.Join(deltas, "") != want || full.text.String() != want || stream.text.Len() != 0 {
		t.Fatalf("%q %q", deltas, full.text.String())
	}
	if !slices.Equal(full.segments, []model.TranscriptSegment{{Start: 0, End: .32, Text: "中"}, {Start: .32, End: 1, Text: "Zürich"}}) {
		t.Fatal(full.segments)
	}
	var tail transcript
	tail.append("\xe4", false)
	tail.append("", true)
	if tail.text.String() != "\uFFFD" {
		t.Fatalf("incomplete final byte: %q", tail.text.String())
	}
}

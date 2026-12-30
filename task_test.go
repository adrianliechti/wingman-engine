package engine

import (
	"context"
	"errors"
	"iter"
	"math"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/pkg/model"
)

// This checkpoint can implement several operations. Only the interface
// selected at open time should be visible through a particular Engine.
type taskFixture struct{ closes int }

func (f *taskFixture) Close() { f.closes++ }

func (*taskFixture) Embed(context.Context, EmbedRequest) (EmbedResult, error) {
	return EmbedResult{InputTokens: 7}, nil
}

func (*taskFixture) Rerank(context.Context, RerankRequest) (RerankResult, error) {
	return RerankResult{InputTokens: 8}, nil
}

func (*taskFixture) Decide(context.Context, DecisionRequest) (DecisionResult, error) {
	return DecisionResult{InputTokens: 9}, nil
}

func (*taskFixture) Transcribe(context.Context, TranscribeRequest) (Transcription, error) {
	return Transcription{Text: "recording"}, nil
}

func (*taskFixture) Synthesize(context.Context, SpeechRequest) iter.Seq2[model.Synthesis, error] {
	return func(yield func(model.Synthesis, error) bool) {
		for i := range 2 {
			if !yield(model.Synthesis{Samples: []float32{float32(i)}, SampleRate: 16000}, nil) {
				return
			}
		}
	}
}

type liveFixture struct{ *taskFixture }

func (liveFixture) TranscribeStream(_ context.Context, _ TranscribeRequest, chunks iter.Seq2[[]float32, error]) iter.Seq2[string, error] {
	return func(yield func(string, error) bool) {
		for _, err := range chunks {
			if !yield("live", err) {
				return
			}
		}
	}
}

func TestTaskInterfaces(t *testing.T) {
	ctx := context.Background()
	for _, task := range []string{"embed", "rerank", "decide", "speech", "transcribe"} {
		t.Run(task, func(t *testing.T) {
			m := new(taskFixture)
			e := &Engine{slot: make(chan struct{}, 1)}
			switch task {
			case "embed":
				e.embedder = m
				if out, err := e.Embed(ctx, EmbedRequest{}); err != nil || out.InputTokens != 7 {
					t.Fatal(out, err)
				}
				if _, err := e.Rerank(ctx, RerankRequest{}); !errors.Is(err, ErrInvalidRequest) {
					t.Fatal(err)
				}
			case "rerank":
				e.reranker = m
				if out, err := e.Rerank(ctx, RerankRequest{}); err != nil || out.InputTokens != 8 {
					t.Fatal(out, err)
				}
			case "decide":
				e.decider = m
				if out, err := e.Decide(ctx, DecisionRequest{}); err != nil || out.InputTokens != 9 {
					t.Fatal(out, err)
				}
			case "speech":
				e.synthesizer = m
				out, err := e.Synthesize(ctx, SpeechRequest{})
				if err != nil || out.SampleRate != 16000 || !slices.Equal(out.Samples, []float32{0, 1}) {
					t.Fatal(out, err)
				}
			case "transcribe":
				e.transcriber = m
				if out, err := e.Transcribe(ctx, TranscribeRequest{}); err != nil || out.Text != "recording" {
					t.Fatal(out, err)
				}
				var err error
				for _, err = range e.TranscribeStream(ctx, TranscribeRequest{}, nil) {
					break
				}
				if !errors.Is(err, ErrInvalidRequest) {
					t.Fatal(err)
				}
			}
			e.Close()
			e.Close()
			if m.closes != 1 || e.Task() != task || e.StreamsTranscription() || e.VideoFrameIndices(5) != nil {
				t.Fatal(m.closes, e.Task(), e.StreamsTranscription())
			}
			if err := e.acquire(ctx, task); !errors.Is(err, errClosed) {
				t.Fatal(err)
			}
		})
	}
}

func TestVideoFrameIndices(t *testing.T) {
	omni := testJinaOpen(t, jinaFixture(t, "embed"), Options{})
	clip, err := Open(clipstralFixture(t), Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer clip.Close()
	for _, m := range []*Engine{omni, clip} {
		for _, total := range []int{-1, 0, 1, 5, 16, 32, 67, math.MaxInt} {
			frames := m.VideoFrameIndices(total)
			if total <= 0 {
				if frames != nil {
					t.Fatalf("sampled empty video: %v", frames)
				}
				continue
			}
			count := min(total, 32)
			if m == clip {
				count = 16
			}
			if len(frames) != count || frames[0] != 0 || frames[count-1] != total-1 || !slices.IsSorted(frames) {
				t.Fatalf("unexpected selection for %d frames: %v", total, frames)
			}
		}
	}
	if !slices.Equal(clip.VideoFrameIndices(5), []int{0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4}) {
		t.Fatal("expected rounding to nearest frame")
	}
	if got := omni.VideoFrameIndices(67); got[7] != 14 || got[8] != 17 {
		t.Fatalf("expected rounding down: %v", got)
	}
}

func TestOptionalStreamingTranscriber(t *testing.T) {
	m := liveFixture{new(taskFixture)}
	e := &Engine{transcriber: m, slot: make(chan struct{}, 1)}
	if !e.StreamsTranscription() {
		t.Fatal("streaming capability missing")
	}
	done := make(chan struct{})
	var pieces int
	for text, err := range e.TranscribeStream(context.Background(), TranscribeRequest{}, splitAudio([]float32{0, 0}, 1)) {
		if err != nil || text != "live" {
			t.Fatal(text, err)
		}
		pieces++
		// A shutdown racing with the consumer must wait until the
		// iterator returns and the provider has released its buffers.
		started := make(chan struct{})
		go func() {
			close(started)
			e.Close()
			close(done)
		}()
		<-started
		if m.closes != 0 {
			t.Fatal("closed during transcription")
		}
		break
	}
	if pieces != 1 || !e.StreamsTranscription() || e.Task() != "transcribe" {
		t.Fatal(pieces, e.Task(), e.StreamsTranscription())
	}
	e.Close()
	<-done
	if m.closes != 1 || !e.StreamsTranscription() {
		t.Fatal(m.closes, e.StreamsTranscription())
	}
}

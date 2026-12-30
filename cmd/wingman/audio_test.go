package main

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"testing/iotest"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

func TestAudioFile(t *testing.T) {
	ctx := context.Background()
	data, err := os.ReadFile("../../testdata/speech.wav")
	if err != nil {
		t.Fatal(err)
	}
	want, err := audioFile(ctx, "-", bytes.NewReader(data), 16000, 3)
	if err != nil || len(want) != 37760 {
		t.Fatalf("stdin: %d %v", len(want), err)
	}
	path := filepath.Join(t.TempDir(), "local recording.wav")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	x, err := audioFile(ctx, path, nil, 16000, 3)
	if err != nil || !slices.Equal(want, x) {
		t.Fatal("WAV path differs from stdin", err)
	}
	if _, err := audioFile(ctx, path, nil, 24000, 2); err == nil {
		t.Fatal("overlong recording")
	}
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		return
	}
	cmd := exec.CommandContext(ctx, "ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "flac", "pipe:1")
	cmd.Stdin = bytes.NewReader(data)
	flac, err := cmd.Output()
	if err != nil {
		t.Fatal(err)
	}
	got, err := audioFile(ctx, "-", bytes.NewReader(flac), 16000, 3)
	if err != nil || !slices.Equal(got, want) {
		t.Fatalf("FLAC: %d samples %v", len(got), err)
	}
	if _, err := audioFile(ctx, "-", bytes.NewReader(flac), 16000, 2); err == nil {
		t.Fatal("overlong FLAC")
	}
}

func TestAudioCLI(t *testing.T) {
	dir := t.TempDir()
	if err := testmodel.Write(dir); err != nil {
		t.Fatal(err)
	}
	output := filepath.Join(dir, "existing.wav")
	if err := os.WriteFile(output, []byte("keep"), 0600); err != nil {
		t.Fatal(err)
	}
	for _, cmd := range []string{"speech", "transcribe"} {
		if err := runAudio(cmd, nil, bytes.NewReader(nil), io.Discard); err == nil {
			t.Fatal("missing input")
		}
		args := []string{"-model", dir, "-input", "../../testdata/speech.wav"}
		if cmd == "speech" {
			args = []string{"-model", dir, "-input", "Hello.", "-output", output}
		}
		if err := runAudio(cmd, args, bytes.NewReader(nil), io.Discard); !errors.Is(err, engine.ErrInvalidRequest) {
			t.Fatalf("wrong task %s: %v", cmd, err)
		}
	}
	b, err := os.ReadFile(output)
	if err != nil || string(b) != "keep" {
		t.Fatal("failed synthesis changed output")
	}
}

func TestPCMStream(t *testing.T) {
	input := []byte{0, 128, 0, 0, 255, 127, 0, 64}
	for _, reader := range []io.Reader{bytes.NewReader(input), iotest.OneByteReader(bytes.NewReader(input)), iotest.DataErrReader(bytes.NewReader(input))} {
		var samples []float32
		for part, err := range pcmStream(context.Background(), reader) {
			if err != nil {
				t.Fatal(err)
			}
			samples = append(samples, part...)
		}
		if !slices.Equal(samples, []float32{-1, 0, 32767. / 32768, .5}) {
			t.Fatal(samples)
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	for _, tc := range []struct {
		ctx  context.Context
		want error
	}{{ctx, context.Canceled}, {context.Background(), io.ErrUnexpectedEOF}} {
		var got error
		for _, err := range pcmStream(tc.ctx, bytes.NewReader(input[:3])) {
			got = err
		}
		if !errors.Is(got, tc.want) {
			t.Errorf("got %v, want %v", got, tc.want)
		}
	}
}

func TestVoxtralCommands(t *testing.T) {
	asr, tts := t.TempDir(), t.TempDir()
	if err := testmodel.Realtime(asr); err != nil {
		t.Fatal(err)
	}
	if err := testmodel.VoxtralTTS(tts); err != nil {
		t.Fatal(err)
	}
	samples := engine.SpeechResult{Samples: make([]float32, 1281), SampleRate: 16000}
	for _, tc := range []struct {
		args []string
		data []byte
	}{
		{[]string{"-pcm", "-delay-ms", "80"}, samples.PCM()},
		{[]string{"-stream", "-input", "-"}, samples.WAV()},
	} {
		var out bytes.Buffer
		args := append(tc.args, "-model", asr)
		if err := runAudio("transcribe", args, iotest.OneByteReader(bytes.NewReader(tc.data)), &out); err != nil || out.String() != strings.Repeat("a", 12)+"\n" {
			t.Fatalf("transcribe %v: %q, %v", args, out.String(), err)
		}
	}
	args := []string{"-model", tts, "-input", "Hello!", "-max-tokens", "7", "-voice", "neutral_female", "-seed", "13"}
	var wav, pcm bytes.Buffer
	if err := runAudio("speech", append(args, "-output", "-"), nil, &wav); err != nil {
		t.Fatal(err)
	}
	if err := runAudio("speech", append(args, "-pcm"), nil, &pcm); err != nil {
		t.Fatal(err)
	}
	if pcm.Len() != 7*1920*2 || wav.Len() != pcm.Len()+44 || !bytes.Equal(pcm.Bytes(), wav.Bytes()[44:]) {
		t.Fatal("streamed audio differs from WAV output")
	}
	if err := runAudio("speech", append(args, "-voice", "missing"), nil, io.Discard); !errors.Is(err, engine.ErrInvalidRequest) {
		t.Fatal(err)
	}
	if err := runAudio("speech", append(args, "-pcm", "-output", "speech.wav"), nil, io.Discard); err == nil {
		t.Fatal("ignored PCM output path")
	}
}

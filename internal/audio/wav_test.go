package audio

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"math"
	"slices"
	"testing"
)

func TestWAV(t *testing.T) {
	x := []float32{-1.5, -.5, 0, .25, 1}
	b := WAV(x, 24000)
	if !bytes.Equal(b[44:], PCM16(x)) || len(b) != 44+2*len(x) || binary.LittleEndian.Uint32(b[24:]) != 24000 {
		t.Fatal("incorrect PCM16 header or data")
	}
	got, err := Decode(context.Background(), b, 24000, len(x))
	if err != nil || !slices.Equal(got, []float32{-1, -.5, 0, .25, 32767. / 32768}) {
		t.Fatalf("PCM round trip: %v %v", got, err)
	}
	if _, err := DecodeWAV(b, 24000, len(x)-1); err == nil {
		t.Fatal("sample limit ignored")
	}
	if _, err := DecodeWAV(b, 16000, 3); err == nil {
		t.Fatal("fractional last sample exceeds limit")
	}
	if x, err := DecodeWAV(b, 16000, 4); err != nil || len(x) != 4 {
		t.Fatalf("downsampling: %v %v", x, err)
	}
	for i := range len(b) {
		if _, err := DecodeWAV(b[:i], 24000, 32); err == nil {
			t.Fatalf("accepted truncated file of size %d", i)
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := Decode(ctx, b, 24000, len(x)); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled: %v", err)
	}
}

func TestStreamingWAV(t *testing.T) {
	want := []float32{-.5, 0, .75}
	b := WAV(want, 16000)
	le := binary.LittleEndian
	le.PutUint32(b[40:], math.MaxUint32)
	if _, err := DecodeWAV(b, 16000, 3); err == nil {
		t.Fatal("accepted oversized chunk in fixed-size file")
	}
	le.PutUint32(b[4:], math.MaxUint32)
	if got, err := DecodeWAV(b, 16000, 3); err != nil || !slices.Equal(got, want) {
		t.Fatalf("streamed WAV: %v %v", got, err)
	}
	if _, err := DecodeWAV(b[:len(b)-1], 16000, 3); err == nil {
		t.Fatal("accepted partial sample")
	}
	if _, err := DecodeWAV(b, 16000, 2); err == nil {
		t.Fatal("stream bypassed sample limit")
	}
}

func TestWAVFormats(t *testing.T) {
	le := binary.LittleEndian
	for _, tc := range []struct {
		bits, format uint16
		data         []byte
	}{
		{8, 1, []byte{0, 192}},
		{16, 1, []byte{0, 128, 0, 64}},
		{24, 1, []byte{0, 0, 128, 0, 0, 64}},
		{32, 1, []byte{0, 0, 0, 128, 0, 0, 0, 64}},
		{32, 3, le.AppendUint32(le.AppendUint32(nil, math.Float32bits(-1)), math.Float32bits(0.5))},
		{64, 3, le.AppendUint64(le.AppendUint64(nil, math.Float64bits(-1)), math.Float64bits(0.5))},
	} {
		// A padded odd-length metadata chunk precedes one stereo frame.
		b := WAV(nil, 16000)[:36]
		b = append(b, []byte("JUNK\x01\x00\x00\x00x\x00data")...)
		b = append(le.AppendUint32(b, uint32(len(tc.data))), tc.data...)
		le.PutUint32(b[4:], uint32(len(b)-8))
		le.PutUint16(b[20:], tc.format)
		le.PutUint16(b[22:], 2)
		le.PutUint32(b[28:], 16000*uint32(len(tc.data)))
		le.PutUint16(b[32:], uint16(len(tc.data)))
		le.PutUint16(b[34:], tc.bits)
		x, err := DecodeWAV(b, 16000, 1)
		if err != nil || len(x) != 1 || x[0] != -.25 {
			t.Errorf("format %d bits %d: %v %v", tc.format, tc.bits, x, err)
		}
	}
}

func TestBadWAV(t *testing.T) {
	for _, change := range []func([]byte){
		func(b []byte) { b[20] = 2 },
		func(b []byte) { b[22] = 0 },
		func(b []byte) { b[32] = 1 },
		func(b []byte) { b[40] = 255 },
		func(b []byte) { clear(b[24:28]) },
		func(b []byte) { b[20] = 3; b[32] = 4; b[34] = 32; binary.LittleEndian.PutUint32(b[44:], 0x7fc00000) },
	} {
		b := WAV([]float32{0, 0}, 16000)
		change(b)
		if _, err := DecodeWAV(b, 16000, 10); err == nil {
			t.Fatal("accepted invalid WAV")
		}
	}
}

func FuzzDecodeWAV(f *testing.F) {
	f.Add(WAV([]float32{.25, 0, -1, 1}, 24000))
	f.Add([]byte("RIFF"))
	f.Fuzz(func(t *testing.T, data []byte) {
		x, err := DecodeWAV(data, 16000, 16000)
		if err == nil && (len(x) < 1 || len(x) > 16000) {
			t.Fatalf("invalid decoded length %d", len(x))
		}
	})
}

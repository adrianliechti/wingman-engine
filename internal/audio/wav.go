package audio

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// PCM16 encodes normalized samples as signed, little-endian 16-bit PCM.
func PCM16(x []float32) []byte {
	return encode16(x, false, 0)
}

// DecodePCM16 reads len(dst) signed, little-endian mono samples.
func DecodePCM16(dst []float32, data []byte) {
	for i := range dst {
		dst[i] = float32(int16(binary.LittleEndian.Uint16(data[2*i:]))) / 32768
	}
}

// WAV encodes a mono PCM16 RIFF file.
func WAV(x []float32, rate int) []byte {
	return encode16(x, true, rate)
}

func encode16(x []float32, wav bool, rate int) []byte {
	off := 0
	if wav {
		off = 44
	}
	b := make([]byte, off+len(x)*2)
	le := binary.LittleEndian
	if wav {
		copy(b, "RIFF")
		le.PutUint32(b[4:], uint32(len(b)-8))
		copy(b[8:], "WAVEfmt ")
		le.PutUint32(b[16:], 16)
		le.PutUint16(b[20:], 1)
		le.PutUint16(b[22:], 1)
		le.PutUint32(b[24:], uint32(rate))
		le.PutUint32(b[28:], uint32(2*rate))
		le.PutUint16(b[32:], 2)
		le.PutUint16(b[34:], 16)
		copy(b[36:], "data")
		le.PutUint32(b[40:], uint32(len(x)*2))
	}
	for i, v := range x {
		s := int16(max(-32768, min(32767, math.Round(float64(v)*32768))))
		le.PutUint16(b[off+i*2:], uint16(s))
	}
	return b
}

// DecodeWAV accepts PCM and IEEE float WAV files. Mix channels before
// resampling and reject oversized or truncated chunks before allocation.
func DecodeWAV(b []byte, rate, limit int) ([]float32, error) {
	if rate < 8000 || rate > 384000 || limit <= 0 {
		return nil, errors.New("invalid output sample rate or sample limit")
	}
	bad := errors.New("invalid or truncated WAV")
	le := binary.LittleEndian
	if len(b) < 12 || string(b[:4]) != "RIFF" || string(b[8:12]) != "WAVE" {
		return nil, bad
	}
	end := int64(le.Uint32(b[4:])) + 8
	// Writers such as FFmpeg cannot seek back to fill in chunk lengths
	// when piping WAV. Only a streaming data chunk may run through EOF.
	stream := end == math.MaxUint32+8
	if stream {
		end = int64(len(b))
	}
	if end > int64(len(b)) || end < 12 {
		return nil, bad
	}
	var format, data []byte
	for b = b[12:end]; len(b) >= 8; {
		size := int64(le.Uint32(b[4:]))
		if stream && size == math.MaxUint32 && string(b[:4]) == "data" {
			size = int64(len(b) - 8)
		}
		if size > int64(len(b)-8) {
			return nil, bad
		}
		chunk := b[8 : 8+size]
		switch string(b[:4]) {
		case "fmt ":
			format = chunk
		case "data":
			data = chunk
		}
		b = b[8+size:]
		if size%2 != 0 && len(b) != 0 {
			b = b[1:]
		}
	}
	if len(format) < 16 || len(data) == 0 {
		return nil, bad
	}
	kind := le.Uint16(format)
	if kind == 0xfffe && len(format) >= 40 {
		kind = le.Uint16(format[24:])
	}
	ch := int(le.Uint16(format[2:]))
	from := int(le.Uint32(format[4:]))
	bits := int(le.Uint16(format[14:]))
	if (kind != 1 || bits != 8 && bits != 16 && bits != 24 && bits != 32) && (kind != 3 || bits != 32 && bits != 64) {
		return nil, fmt.Errorf("unsupported WAV format %d (%d bits)", kind, bits)
	}
	width := bits / 8
	if from < 8000 || from > 384000 || ch < 1 || ch > 32 || int(le.Uint16(format[12:])) != width*ch || len(data)%(width*ch) != 0 {
		return nil, bad
	}
	n := len(data) / (width * ch)
	if (int64(n)*int64(rate)+int64(from)-1)/int64(from) > int64(limit) {
		return nil, fmt.Errorf("audio exceeds %d seconds", limit/rate)
	}
	x := make([]float32, n)
	for i := range x {
		var sum float64
		for range ch {
			switch {
			case kind == 3 && bits == 32:
				sum += float64(math.Float32frombits(le.Uint32(data)))
			case kind == 3:
				sum += math.Float64frombits(le.Uint64(data))
			case bits == 8:
				sum += (float64(data[0]) - 128) / 128
			case bits == 16:
				sum += float64(int16(le.Uint16(data))) / 32768
			case bits == 24:
				sum += float64(int32(data[0])<<8|int32(data[1])<<16|int32(data[2])<<24) / (1 << 31)
			case bits == 32:
				sum += float64(int32(le.Uint32(data))) / (1 << 31)
			}
			data = data[width:]
		}
		x[i] = float32(sum / float64(ch))
		if math.IsNaN(sum) || math.IsInf(float64(x[i]), 0) {
			return nil, bad
		}
	}
	return Resample(x, from, rate), nil
}

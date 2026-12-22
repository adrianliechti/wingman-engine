package audio

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os/exec"
	"strconv"
)

// Decode handles WAV in-process. For compressed audio, feed only the
// supplied bytes to ffmpeg. No file or network protocols are enabled.
func Decode(ctx context.Context, data []byte, rate, limit int) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(data) == 0 {
		return nil, fmt.Errorf("empty audio")
	}
	if bytes.HasPrefix(data, []byte("RIFF")) {
		return DecodeWAV(data, rate, limit)
	}
	hz := strconv.Itoa(rate)
	cmd := exec.CommandContext(ctx, "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "pipe",
		"-format_whitelist", "aac,flac,mp3,ogg,mov,matroska,webm,mp4,m4a,3gp,3g2,mj2",
		"-i", "pipe:0", "-map", "0:a:0", "-ac", "1", "-ar", hz,
		"-af", fmt.Sprintf("aresample=%d,atrim=end_sample=%d", rate, limit+1), "-f", "f32le", "pipe:1")
	cmd.Stdin = bytes.NewReader(data)
	raw, err := cmd.Output()
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	if err != nil {
		return nil, fmt.Errorf("expected WAV or audio decodable with ffmpeg: %w", err)
	}
	if len(raw) == 0 || len(raw)%4 != 0 || len(raw)/4 > limit {
		return nil, fmt.Errorf("expected non-empty audio of at most %d seconds", limit/rate)
	}
	x := make([]float32, len(raw)/4)
	for i := range x {
		x[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return x, nil
}

package chatterbox

import (
	"archive/zip"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"io"
	"os"
)

// T3 uses a speaker embedding and up to 15s of speech codes. S3Gen
// conditions on a separate embedding, speech codes and 50 Hz mel frames.
type voice struct {
	speaker, embedding, features []float32
	prompt, codes                []int
}

// PyTorch stores raw little-endian tensor storages in a ZIP. Only use
// known layouts authenticated by the pinned file hash. No pickle code is
// read or executed. The caller closes the file after reading the entries.
func openArchive(path string, size int64, digest string) (*os.File, *zip.Reader, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	h := sha256.New()
	n, err := io.Copy(h, io.LimitReader(f, size+1))
	if err != nil || n != size || fmt.Sprintf("%x", h.Sum(nil)) != digest {
		f.Close()
		return nil, nil, fmt.Errorf("expected the pinned checkpoint at %s", path)
	}
	z, err := zip.NewReader(f, size)
	if err != nil {
		f.Close()
		return nil, nil, err
	}
	return f, z, nil
}

// The prompt_feat storage in conds.pt is a transposed view.
func loadVoice(path string) (*voice, error) {
	const digest = "b1852099306fd6a7814eb9d0bd10186caba7249596cc23868f78a0eefbfa5033"
	f, z, err := openArchive(path, 169454, digest)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	v := &voice{speaker: make([]float32, 256), prompt: make([]int, 375), codes: make([]int, 250), embedding: make([]float32, 192)}
	feat := make([]float32, 500*80)
	for id, dst := range map[int]any{0: v.speaker, 1: make([]int64, 375), 3: make([]int64, 250), 5: feat, 6: v.embedding} {
		file, err := z.Open(fmt.Sprintf("conds/data/%d", id))
		if err != nil {
			return nil, err
		}
		err = binary.Read(file, binary.LittleEndian, dst)
		file.Close()
		if err != nil {
			return nil, err
		}
		if ids, ok := dst.([]int64); ok {
			out := v.codes
			if id == 1 {
				out = v.prompt
			}
			for i, x := range ids {
				if x < 0 || x >= speechCodes {
					return nil, fmt.Errorf("invalid speech code %d", x)
				}
				out[i] = int(x)
			}
		}
	}
	v.features = make([]float32, len(feat))
	for i, x := range feat {
		v.features[(i%500)*80+i/500] = x
	}
	return v, nil
}

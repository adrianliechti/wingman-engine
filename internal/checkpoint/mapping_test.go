//go:build (darwin || linux) && (arm64 || amd64)

package checkpoint

import (
	"encoding/binary"
	"hash/crc32"
	"os"
	"path/filepath"
	"testing"
)

func TestMappedCacheChecksum(t *testing.T) {
	// An exact MiB of packed values followed by scales and biases, so
	// validation must read past the first full buffer and cover the tail.
	const groups = (1 << 20) / (blockWidth / 2)
	body := make([]byte, groups*(blockWidth/2+8))
	body[0], body[len(body)-1] = 3, 5
	data := binary.LittleEndian.AppendUint32(body, crc32.ChecksumIEEE(body))
	path := filepath.Join(t.TempDir(), "weights.wq")
	check := func(data []byte, valid bool) {
		t.Helper()
		if err := os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
		w := Weight{Bits: 4}
		defer w.Close()
		if got := w.mapCache(path, len(body)); got != valid {
			t.Fatalf("mapCache returned %v, want %v", got, valid)
		}
	}
	check(data, true)
	for _, i := range []int{0, len(body) - 1, len(data) - 1} {
		data[i] ^= 1
		check(data, false)
		data[i] ^= 1
	}
	check(data[:len(data)-1], false)
	check(append(data, 0), false)
}

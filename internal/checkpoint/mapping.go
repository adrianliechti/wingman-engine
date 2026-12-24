//go:build (darwin || linux) && (arm64 || amd64)

package checkpoint

import (
	"encoding/binary"
	"hash/crc32"
	"io"
	"os"
	"runtime"
	"sync"
	"syscall"
)

func (w *Weight) mapSource(f *os.File, offset, size int64, device bool) bool {
	st, err := f.Stat()
	if err != nil || offset < 0 || size > st.Size()-offset {
		return false
	}
	prefix := offset % int64(os.Getpagesize())
	prot := syscall.PROT_READ
	if device {
		// Metal requires writable pages even for immutable weight buffers.
		prot |= syscall.PROT_WRITE
	}
	data, err := syscall.Mmap(int(f.Fd()), offset-prefix, int(size+prefix), prot, syscall.MAP_PRIVATE)
	if err != nil {
		return false
	}
	w.mapping = data
	w.Data = data[prefix:]
	return true
}

// Cache updates use rename, keeping active mappings immutable.
func (w *Weight) mapCache(path string, length int) bool {
	if length < 1<<20 {
		return false
	}
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil || st.Size() != int64(length+4) {
		return false
	}
	data, err := syscall.Mmap(int(f.Fd()), 0, length+4, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE)
	if err != nil {
		return false
	}
	if !validMapping(f, 0, data[:length], binary.LittleEndian.Uint32(data[length:])) {
		unmapCache(data)
		return false
	}
	w.mapping = data
	w.Data = data[:length:length]
	return true
}

var checksumBuffers = sync.Pool{New: func() any { return new([1 << 20]byte) }}

func validMapping(f *os.File, offset int64, data []byte, want uint32) bool {
	if runtime.GOOS != "darwin" {
		return crc32.ChecksumIEEE(data) == want
	}
	// On macOS, faulting in every page of a large mapping serializes disk
	// reads. Validate the same open file with sequential, buffered reads.
	// Cache writers replace files by rename, so the mapping stays valid.
	buf := checksumBuffers.Get().(*[1 << 20]byte)
	defer checksumBuffers.Put(buf)
	h := crc32.NewIEEE()
	size := int64(len(data))
	n, err := io.CopyBuffer(h, io.NewSectionReader(f, offset, size), buf[:])
	return err == nil && n == size && h.Sum32() == want
}

func unmapCache(data []byte) { _ = syscall.Munmap(data) }

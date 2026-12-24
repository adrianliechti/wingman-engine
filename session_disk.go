package engine

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"time"
)

// The engine slot serializes access. Files are private to a trusted local
// user. The checksum detects damage, it does not authenticate untrusted data.
type sessionDisk struct {
	dir    string
	budget int64
	model  [32]byte
}

// Change the version whenever the ordering or meaning of saved history
// changes. Token IDs are matched against the request using a digest.
var sessionMagic = [8]byte{'W', 'M', 'S', 'E', 'S', 'S', 0, 1}

type diskHeader struct {
	Magic             [8]byte
	ID, Media, Prefix [32]byte
	Tokens            uint64
	Lifetime          int64
}

func openSessionDisk(model string, o Options, pack *PackageInfo) (*sessionDisk, error) {
	dir := o.SessionCacheDir
	if dir == "" {
		home, err := HomeDir()
		if err != nil {
			return nil, err
		}
		dir = filepath.Join(home, "cache", "sessions")
	}
	dir, err := filepath.Abs(dir)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(dir, 0700); err != nil {
		return nil, err
	}
	d := &sessionDisk{dir: dir, budget: o.SessionDiskBytes}
	h := sha256.New()
	if pack != nil {
		fmt.Fprintf(h, "wingman=%s\n", pack.ID)
	}
	if o.Backend == "" {
		o.Backend = "cpu"
	}
	if o.KVBits == 0 {
		o.KVBits = 32
	}
	fmt.Fprintf(h, "%x %s %s %q %d %d %d %d %d %t %t %d\n", sessionMagic, runtime.GOOS, runtime.GOARCH, o.Backend,
		o.Context, o.Bits, o.ExpertBits, o.ExpertGroupSize, o.KVBits, o.MTP, o.DraftTree, o.DraftTokens)
	if o.Parallel > 1 {
		fmt.Fprintf(h, "prefill-quantum=%d\n", o.PrefillQuantum)
	}
	for _, key := range []string{"WINGMAN_CUDA_BATCH", "WINGMAN_CUDA_GROUPED", "WINGMAN_CUDA_TENSOR", "WINGMAN_CUDA_ATTENTION", "WINGMAN_CUDA_FP4", "WINGMAN_CUDA_FP16", "WINGMAN_CUDA_MUSE_INT24", "WINGMAN_METAL_BATCH", "WINGMAN_METAL_GROUPED"} {
		fmt.Fprintf(h, "%s=%q\n", key, os.Getenv(key))
	}
	// Match the weight cache's shard identity without reading the payload
	// of a multi-gigabyte model again at open.
	for _, root := range []string{model, o.DFlash2} {
		if root == "" {
			continue
		}
		root, err = filepath.Abs(root)
		if err != nil {
			return nil, err
		}
		entries, err := os.ReadDir(root)
		if err != nil {
			return nil, err
		}
		for _, entry := range entries {
			if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".safetensors") && !strings.HasSuffix(entry.Name(), ".json") {
				continue
			}
			path, err := filepath.EvalSymlinks(filepath.Join(root, entry.Name()))
			if err != nil {
				return nil, err
			}
			info, err := os.Stat(path)
			if err != nil {
				return nil, err
			}
			fmt.Fprintf(h, "%q %q %d %d\n", entry.Name(), path, info.Size(), info.ModTime().UnixNano())
		}
		if info, err := os.Stat(filepath.Join(root, "tokenizer-compat", "tokenizer.json")); err == nil {
			fmt.Fprintf(h, "compat %d %d\n", info.Size(), info.ModTime().UnixNano())
		}
	}
	h.Sum(d.model[:0])
	if err := d.prune(); err != nil {
		return nil, err
	}
	return d, nil
}

func (d *sessionDisk) file(key string) (string, [32]byte) {
	h := sha256.New()
	h.Write(d.model[:])
	io.WriteString(h, key)
	var id [32]byte
	h.Sum(id[:0])
	return filepath.Join(d.dir, fmt.Sprintf("wm-session-%x.bin", id)), id
}

func (d *sessionDisk) drop(key string) {
	path, _ := d.file(key)
	if st, err := os.Lstat(path); err == nil && st.Mode().IsRegular() {
		_ = os.Remove(path)
	}
}

func promptDigest(ids []int) [32]byte {
	h := sha256.New()
	var buf [4096]byte
	for len(ids) > 0 {
		n := min(len(ids), len(buf)/4)
		for i, id := range ids[:n] {
			binary.LittleEndian.PutUint32(buf[4*i:], uint32(id))
		}
		h.Write(buf[:4*n])
		ids = ids[n:]
	}
	var digest [32]byte
	h.Sum(digest[:0])
	return digest
}

// Images after the saved boundary do not affect the snapshot.
func mediaDigest(media []mediaKey, tokens int) [32]byte {
	var digest [32]byte
	if len(media) == 0 || media[0].start >= tokens {
		return digest
	}
	h := sha256.New()
	for _, m := range media {
		if m.start >= tokens {
			break
		}
		fmt.Fprintf(h, "%d/%x/", m.start, m.hash)
	}
	h.Sum(digest[:0])
	return digest
}

func (e *Engine) snapshotBytes(n int) int64 {
	return int64(binary.Size(diskHeader{})+sha256.Size+4*e.cfg.Vocab) + e.run.HistoryBytes(n, true)
}

func openSnapshot(path string) (*os.File, os.FileInfo, error) {
	st, err := os.Lstat(path)
	if err != nil {
		return nil, nil, err
	}
	if !st.Mode().IsRegular() {
		return nil, nil, os.ErrInvalid
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	info, err := f.Stat()
	if err != nil || !os.SameFile(st, info) {
		f.Close()
		return nil, nil, os.ErrInvalid
	}
	return f, info, nil
}

// A failed or incomplete read falls back to a forward from position zero.
// No decoder operation may consume the restored rows before verification.
func (e *Engine) restoreDisk(ctx context.Context, ids []int) (int64, error) {
	path, id := e.disk.file(e.cacheKey)
	f, st, err := openSnapshot(path)
	if err != nil {
		return 0, nil
	}
	defer f.Close()
	h := sha256.New()
	src := io.TeeReader(f, h)
	var header diskHeader
	if binary.Read(src, binary.LittleEndian, &header) != nil || header.Magic != sessionMagic ||
		header.ID != id || header.Tokens == 0 || header.Tokens > uint64(len(ids)) ||
		header.Lifetime <= 0 || !time.Now().Before(st.ModTime().Add(time.Duration(header.Lifetime))) {
		return 0, nil
	}
	n := int(header.Tokens)
	if st.Size() > e.disk.budget || st.Size() != e.snapshotBytes(n) || header.Media != mediaDigest(e.media, n) || header.Prefix != promptDigest(ids[:n]) {
		return 0, nil
	}
	logits := make([]float32, e.cfg.Vocab)
	if binary.Read(src, binary.LittleEndian, logits) != nil {
		return 0, nil
	}
	if err := e.run.LoadHistory(ctx, src, ids[:n], true); err != nil {
		return 0, ctx.Err()
	}
	var checksum [32]byte
	if _, err := io.ReadFull(f, checksum[:]); err != nil || !bytes.Equal(checksum[:], h.Sum(nil)) {
		return 0, nil
	}
	e.record(ids[:n], n)
	if e.slots > 0 && e.slots < e.limit && n >= e.window {
		// Spare rows before the live window were deliberately omitted.
		e.rewindFloor = n
	}
	if err := e.savePrompt(ctx, logits); err != nil {
		return 0, err
	}
	return st.Size(), nil
}

// Save only the last marked boundary. Failures to retain an optional copy
// (including a full disk) must not turn a successful prefill into an error.
func (e *Engine) persistDisk(ctx context.Context, ttl time.Duration, retry bool) int64 {
	n := len(e.prefix)
	size := e.snapshotBytes(n)
	if size > e.disk.budget || ctx.Err() != nil {
		return 0
	}
	path, id := e.disk.file(e.cacheKey)
	header := diskHeader{sessionMagic, id, mediaDigest(e.media, n), promptDigest(e.prefix), uint64(n), int64(cacheLifetime(ttl))}
	if retry {
		if f, st, err := openSnapshot(path); err == nil {
			var old diskHeader
			match := st.Size() == size && binary.Read(f, binary.LittleEndian, &old) == nil && old == header
			f.Close()
			if match {
				now := time.Now()
				if os.Chtimes(path, now, now) == nil {
					return 0
				}
			}
		}
	}
	f, err := os.CreateTemp(e.disk.dir, ".wm-session-*")
	if err != nil {
		return 0
	}
	defer os.Remove(f.Name())
	h := sha256.New()
	w := io.MultiWriter(f, h)
	write := func() error {
		if err := binary.Write(w, binary.LittleEndian, &header); err != nil {
			return err
		}
		if err := binary.Write(w, binary.LittleEndian, e.promptLogits); err != nil {
			return err
		}
		if err := e.run.SaveHistory(ctx, w, n, true); err != nil {
			return err
		}
		if _, err := f.Write(h.Sum(nil)); err != nil {
			return err
		}
		return f.Sync()
	}
	err = write()
	if closeErr := f.Close(); err != nil || closeErr != nil || ctx.Err() != nil {
		return 0
	}
	if os.Rename(f.Name(), path) != nil {
		return 0
	}
	if e.disk.prune() != nil {
		return 0
	}
	return size
}

// Only evict regular files in our namespace. Modified time tracks last use.
func (d *sessionDisk) prune() error {
	entries, err := os.ReadDir(d.dir)
	if err != nil {
		return err
	}
	var files []os.FileInfo
	var used int64
	now := time.Now()
	for _, entry := range entries {
		name := entry.Name()
		if len(name) != len("wm-session-.bin")+64 || !strings.HasPrefix(name, "wm-session-") || !strings.HasSuffix(name, ".bin") {
			continue
		}
		if _, err := hex.DecodeString(name[len("wm-session-") : len(name)-4]); err != nil {
			continue
		}
		path := filepath.Join(d.dir, name)
		f, st, err := openSnapshot(path)
		if err != nil {
			continue
		}
		var header diskHeader
		err = binary.Read(f, binary.LittleEndian, &header)
		f.Close()
		if err != nil || header.Magic != sessionMagic || header.Lifetime <= 0 || !now.Before(st.ModTime().Add(time.Duration(header.Lifetime))) {
			if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
				return err
			}
			continue
		}
		files = append(files, st)
		used += st.Size()
	}
	slices.SortFunc(files, func(a, b os.FileInfo) int { return a.ModTime().Compare(b.ModTime()) })
	for _, st := range files {
		if used <= d.budget {
			break
		}
		if err := os.Remove(filepath.Join(d.dir, st.Name())); err != nil && !os.IsNotExist(err) {
			return err
		}
		used -= st.Size()
	}
	return nil
}

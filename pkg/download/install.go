//go:build go1.25

package download

import (
	"context"
	"crypto/sha256"
	"fmt"
	"hash"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// Install downloads a pinned model into dir and returns its absolute path.
// Name may be a catalog ID or full repository name. Cancel the context to
// pause, then call Install again with the same arguments to resume. Progress
// is optional. Calls are serialized and include cached and resumed bytes.
func Install(ctx context.Context, dir, name string, progress func(written, total int64)) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	dir, err := filepath.Abs(dir)
	if err != nil {
		return "", err
	}
	m := New(dir, nil)
	for _, s := range m.snapshots {
		if name == s.id() || name == s.repo {
			if err := m.install(ctx, s, progress); err != nil {
				return "", err
			}
			return filepath.Join(dir, s.id()), nil
		}
	}
	return "", fmt.Errorf("%w: %q", ErrUnknown, name)
}

// Check every digest when reusing an existing installation. List uses
// the cheaper tree and size checks so UIs can poll it during a transfer.
func (s snapshot) verify(ctx context.Context, dir string, p *progress) error {
	if !s.matches(dir) {
		return fmt.Errorf("existing folder %s does not match %s", dir, s.repo)
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return err
	}
	defer root.Close()
	for _, f := range s.files {
		if err := verify(ctx, root, filepath.FromSlash(f.name), f, p.digest()); err != nil {
			return fmt.Errorf("%s: %w", f.name, err)
		}
	}
	return ctx.Err()
}

type progress struct {
	mu             sync.Mutex
	written, total int64
	last           time.Time
	report         func(int64, int64)
}

func (p *progress) digest() hash.Hash {
	h := sha256.New()
	if p.report == nil {
		return h
	}
	return &fileDigest{Hash: h, progress: p}
}

// Count each file offset once, even if an invalid cache entry or an
// ignored Range header makes us hash the same prefix a second time.
type fileDigest struct {
	hash.Hash
	progress     *progress
	offset, high int64
}

func (d *fileDigest) Reset() {
	d.Hash.Reset()
	d.offset = 0
}

func (d *fileDigest) Write(b []byte) (int, error) {
	n, err := d.Hash.Write(b)
	d.offset += int64(n)
	if d.offset > d.high {
		p := d.progress
		p.mu.Lock()
		p.written += d.offset - d.high
		// Announce the first bytes of each file promptly. Coalesce
		// subsequent reads so a fast cache cannot flood a UI event loop.
		if p.written < p.total && (d.high == 0 || time.Since(p.last) >= 100*time.Millisecond) {
			p.last = time.Now()
			p.report(p.written, p.total)
		}
		d.high = d.offset
		p.mu.Unlock()
	}
	return n, err
}

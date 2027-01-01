//go:build go1.25

package download

import (
	"context"
	"errors"
	"fmt"
	"hash"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"time"
)

func (m *Manager) install(ctx context.Context, s snapshot, report func(int64, int64)) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	p := &progress{total: s.size, report: report}
	if report != nil {
		report(0, s.size)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	dir := filepath.Join(m.dir, s.id())
	_, err := os.Lstat(dir)
	switch {
	case err == nil:
		err = s.verify(ctx, dir, p)
	case errors.Is(err, os.ErrNotExist):
		err = m.download(ctx, s, dir, p)
	}
	if err == nil && report != nil {
		report(s.size, s.size)
	}
	return err
}

func (m *Manager) download(ctx context.Context, s snapshot, dir string, p *progress) error {
	if err := os.MkdirAll(m.dir, 0o755); err != nil {
		return err
	}
	stage := filepath.Join(m.dir, s.staging())
	if err := os.Mkdir(stage, 0o700); err != nil && !errors.Is(err, os.ErrExist) {
		return err
	}
	if info, err := os.Lstat(stage); err != nil || !info.IsDir() {
		return errors.New("invalid partial download folder")
	}
	// Other applications can be using this same models directory.
	lock, err := lockStage(stage)
	if err != nil {
		return fmt.Errorf("cannot lock partial download for %s: %w", s.id(), err)
	}
	defer lock.Close()
	if err := m.checkDestination(s.id()); err != nil {
		return err
	}
	if err := m.stage(ctx, s, stage, p); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if !s.matches(stage) {
		return errors.New("unexpected files in the partial download folder")
	}
	if err := m.checkDestination(s.id()); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	// The scanner ignores dot directories. Publish the verified tree in one step.
	return os.Rename(stage, dir)
}

func (m *Manager) stage(ctx context.Context, s snapshot, stage string, p *progress) error {
	root, err := os.OpenRoot(stage)
	if err != nil {
		return err
	}
	defer root.Close()

	if !m.hub.offline {
		_ = os.MkdirAll(m.hub.dir, 0o755)
	}
	hub, err := os.OpenRoot(m.hub.dir)
	if err == nil {
		defer hub.Close()
	} else if !m.hub.offline {
		slog.Warn("Hugging Face cache unavailable", "error", err)
	}

	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	files := make(chan file, len(s.files))
	for _, f := range s.files {
		files <- f
	}
	close(files)
	var workers sync.WaitGroup
	for range min(4, len(s.files)) {
		workers.Go(func() {
			for f := range files {
				if err := m.fetch(ctx, s, f, root, hub, p.digest()); err != nil {
					cancel(fmt.Errorf("%s: %w", f.path, err))
					return
				}
				// A read-only cache should not prevent a verified local install.
				if hub != nil {
					if err := m.publish(ctx, s, f, root, hub); err != nil && ctx.Err() == nil {
						slog.Warn("Could not populate Hugging Face cache", "file", f.path, "error", err)
					}
				}
			}
		})
	}
	workers.Wait()
	return context.Cause(ctx)
}

var errChecksum = errors.New("SHA-256 mismatch")

func verify(ctx context.Context, root *os.Root, name string, f file, h hash.Hash) error {
	in, err := root.Open(name)
	if err != nil {
		return err
	}
	defer in.Close()
	h.Reset()
	n, err := io.Copy(h, contextReader{ctx, io.LimitReader(in, f.size+1)})
	if err != nil {
		return err
	}
	if n != f.size || fmt.Sprintf("%x", h.Sum(nil)) != f.sha {
		return errChecksum
	}
	return nil
}

func (m *Manager) fetch(ctx context.Context, s snapshot, f file, root, hub *os.Root, digest hash.Hash) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	name := filepath.FromSlash(f.name)
	if err := root.MkdirAll(filepath.Dir(name), 0o755); err != nil {
		return err
	}
	st, err := root.Lstat(name)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if st != nil {
		if !st.Mode().IsRegular() {
			return errors.New("invalid partial file")
		}
		// A complete staged file may already be hard-linked into the Hub.
		// Never truncate or open it for writing, even if verification fails.
		if st.Size() >= f.size {
			if st.Size() == f.size {
				if err := verify(ctx, root, name, f, digest); !errors.Is(err, errChecksum) {
					return err
				}
			}
			if err := root.Remove(name); err != nil {
				return err
			}
			st = nil
		}
	}
	// Preserve any partial network transfer until the staged cache file
	// passes verification. A crash may have left a copy in progress.
	fromCache := f.pendingCache()
	if pending, err := root.Lstat(fromCache); err == nil {
		if !pending.Mode().IsRegular() {
			return errors.New("invalid pending cache file")
		}
		if pending.Size() == f.size {
			if err := verify(ctx, root, fromCache, f, digest); err == nil {
				return root.Rename(fromCache, name)
			} else if !errors.Is(err, errChecksum) {
				return err
			}
		}
		if err := root.Remove(fromCache); err != nil {
			return err
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if cached := s.cached(hub, f); cached != "" {
		err := linkOrCopy(ctx, hub, cached, root, fromCache, false)
		if err == nil {
			err = verify(ctx, root, fromCache, f, digest)
		}
		if err == nil {
			return root.Rename(fromCache, name)
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if removeErr := root.Remove(fromCache); removeErr != nil && !errors.Is(removeErr, os.ErrNotExist) {
			return errors.Join(err, removeErr)
		}
		if m.hub.offline {
			return fmt.Errorf("Hugging Face cache: %w", err)
		}
		slog.Warn("Could not use Hugging Face cache entry", "file", f.path, "error", err)
	}
	if m.hub.offline {
		return errors.New("missing from the Hugging Face cache and HF_HUB_OFFLINE is set")
	}
	target, err := s.fileURL(m.baseURL, f.path)
	if err != nil {
		return err
	}
	out, err := openPartial(root, name, st)
	if err != nil {
		return err
	}
	// Resume after an app restart. Each retry below keeps this digest and
	// file position, even for a shard of several dozen gigabytes.
	digest.Reset()
	offset, err := io.Copy(digest, contextReader{ctx, out})
	if err == nil {
		err = m.transfer(ctx, target, out, digest, offset, f.size)
	}
	if err = errors.Join(err, out.Close()); err != nil {
		return err
	}
	if fmt.Sprintf("%x", digest.Sum(nil)) != f.sha {
		return errors.Join(fmt.Errorf("%w. Retry to download this file again", errChecksum), root.Remove(name))
	}
	return nil
}

// Only append to a private, regular file. A previously verified hard link
// could have been truncated by another program since the last attempt.
func openPartial(root *os.Root, name string, st os.FileInfo) (*os.File, error) {
	if st != nil {
		f, err := root.OpenFile(name, os.O_RDWR, 0)
		if err != nil {
			return nil, err
		}
		current, err := f.Stat()
		if err != nil || !os.SameFile(current, st) {
			f.Close()
			return nil, errors.New("partial file changed while opening")
		}
		private, err := singleLink(f)
		if err == nil && private {
			return f, nil
		}
		f.Close()
		if err != nil {
			return nil, err
		}
		if err := root.Remove(name); err != nil {
			return nil, err
		}
	}
	return root.OpenFile(name, os.O_CREATE|os.O_EXCL|os.O_RDWR, 0o600)
}

func (m *Manager) transfer(ctx context.Context, target string, out *os.File, digest hash.Hash, offset, size int64) error {
	for i := 0; ; i++ {
		delay, err := m.attempt(ctx, target, out, digest, offset, size)
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if err == nil || delay < 0 || i >= 3 {
			return err
		}
		if offset, err = out.Seek(0, io.SeekCurrent); err != nil || offset == size {
			return err
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(max(delay, 500*time.Millisecond<<i)):
		}
	}
}

// On failure, a nonnegative delay means we can retry the original pinned
// URL. This also refreshes any short-lived redirect to object storage.
func (m *Manager) attempt(ctx context.Context, target string, out *os.File, digest hash.Hash, offset, size int64) (time.Duration, error) {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, target, nil)
	if err != nil {
		return -1, err
	}
	m.hub.authorize(req)
	req.Header.Set("Accept-Encoding", "identity")
	if offset > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", offset))
	}
	// Time out a stalled connection, not an entire multi-GB transfer.
	timer := time.AfterFunc(m.hub.timeout, cancel)
	defer timer.Stop()
	resp, err := m.client.Do(req)
	if err != nil {
		// A url.Error can include the signed URL of the redirected request.
		return 0, fmt.Errorf("could not connect to %s", req.URL.Hostname())
	}
	defer resp.Body.Close()

	switch resp.StatusCode {
	case http.StatusPartialContent:
		want := fmt.Sprintf("bytes %d-%d/%d", offset, size-1, size)
		if resp.Header.Get("Content-Range") != want || (resp.ContentLength >= 0 && resp.ContentLength != size-offset) {
			return -1, errors.New("unexpected download range")
		}
	case http.StatusOK:
		if resp.ContentLength >= 0 && resp.ContentLength != size {
			return -1, errors.New("unexpected download size")
		}
		if offset > 0 {
			// The host ignored the range. Never append a full response.
			if err := out.Truncate(0); err != nil {
				return -1, err
			}
			if _, err := out.Seek(0, io.SeekStart); err != nil {
				return -1, err
			}
			offset = 0
			digest.Reset()
		}
	case http.StatusUnauthorized, http.StatusForbidden:
		return -1, fmt.Errorf("access denied (HTTP %d). Check model access and HF_TOKEN", resp.StatusCode)
	default:
		delay := time.Duration(-1)
		if resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode == http.StatusRequestTimeout || resp.StatusCode >= 500 {
			seconds, _ := strconv.Atoi(resp.Header.Get("Retry-After"))
			delay = time.Duration(min(max(seconds, 0), 60)) * time.Second
		}
		return delay, fmt.Errorf("%s returned HTTP %d", req.URL.Hostname(), resp.StatusCode)
	}

	dst := io.MultiWriter(out, digest)
	buf := make([]byte, 256<<10)
	for offset < size {
		timer.Reset(m.hub.timeout)
		n, readErr := resp.Body.Read(buf[:min(int64(len(buf)), size-offset)])
		if n > 0 {
			if _, err := dst.Write(buf[:n]); err != nil {
				return -1, err
			}
			offset += int64(n)
		}
		if readErr != nil && offset < size {
			return 0, io.ErrUnexpectedEOF
		}
	}
	return 0, nil
}

type contextReader struct {
	ctx context.Context
	io.Reader
}

func (r contextReader) Read(p []byte) (int, error) {
	if err := r.ctx.Err(); err != nil {
		return 0, err
	}
	return r.Reader.Read(p)
}

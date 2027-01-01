//go:build go1.25

package download

import (
	"cmp"
	"context"
	"crypto/rand"
	"crypto/sha1" // Git object IDs only. The manifest always verifies SHA-256.
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

const hubURL = "https://huggingface.co"

type hubSettings struct {
	dir, tokenPath   string
	offline, noLinks bool
	timeout          time.Duration
}

func envFlag(name string) bool {
	switch strings.ToUpper(strings.TrimSpace(os.Getenv(name))) {
	case "1", "TRUE", "YES", "ON":
		return true
	}
	return false
}

func hubEnvironment() hubSettings {
	home, _ := os.UserHomeDir()
	expand := func(p string) string {
		if p == "~" || strings.HasPrefix(filepath.ToSlash(p), "~/") {
			return filepath.Join(home, strings.TrimPrefix(filepath.ToSlash(p), "~"))
		}
		return p
	}
	cache := cmp.Or(os.Getenv("XDG_CACHE_HOME"), filepath.Join(home, ".cache"))
	hf := cmp.Or(os.Getenv("HF_HOME"), filepath.Join(cache, "huggingface"))
	dir := cmp.Or(os.Getenv("HF_HUB_CACHE"), os.Getenv("HUGGINGFACE_HUB_CACHE"), filepath.Join(hf, "hub"))
	seconds, _ := strconv.Atoi(os.Getenv("HF_HUB_DOWNLOAD_TIMEOUT"))
	if seconds <= 0 || seconds > 86400 {
		seconds = 30
	}
	return hubSettings{
		dir:       expand(dir),
		tokenPath: expand(cmp.Or(os.Getenv("HF_TOKEN_PATH"), filepath.Join(hf, "token"))),
		offline:   envFlag("HF_HUB_OFFLINE"), noLinks: envFlag("HF_HUB_DISABLE_SYMLINKS"),
		timeout: time.Duration(seconds) * time.Second,
	}
}

// Only send implicit credentials to the Hub itself. A configured mirror
// or a redirect to a signed CDN URL must not receive the user's token.
func (h hubSettings) authorize(req *http.Request) {
	if req.URL.Scheme != "https" || req.URL.Host != "huggingface.co" || envFlag("HF_HUB_DISABLE_IMPLICIT_TOKEN") {
		return
	}
	token := cmp.Or(os.Getenv("HF_TOKEN"), os.Getenv("HUGGING_FACE_HUB_TOKEN"))
	if token == "" {
		if st, err := os.Stat(h.tokenPath); err == nil && st.Mode().IsRegular() && st.Size() < 4096 {
			data, _ := os.ReadFile(h.tokenPath)
			token = string(data)
		}
	}
	if token = strings.TrimSpace(token); token != "" && !strings.ContainsAny(token, "\r\n") {
		req.Header.Set("Authorization", "Bearer "+token)
	}
}

func hubRedirect(req *http.Request, via []*http.Request) error {
	if len(via) >= 10 {
		return errors.New("too many redirects")
	}
	if req.URL.Scheme != via[0].URL.Scheme || req.URL.Host != via[0].URL.Host {
		req.Header.Del("Authorization")
	}
	return nil
}

func (s snapshot) fileURL(base, name string) (string, error) {
	u, err := url.Parse(base)
	if err != nil || u.Host == "" || u.User != nil || u.RawQuery != "" || u.Fragment != "" || (u.Scheme != "https" && u.Scheme != "http") {
		return "", errors.New("invalid Hugging Face endpoint")
	}
	return u.JoinPath(s.repo, "resolve", s.revision, name).String(), nil
}

func (s snapshot) hubRepo() string {
	return "models--" + strings.ReplaceAll(s.repo, "/", "--")
}

func (s snapshot) snapshotPath(f file) string {
	return filepath.Join(s.hubRepo(), "snapshots", s.revision, filepath.FromSlash(f.path))
}

func (s snapshot) blobPath(id string) string {
	return filepath.Join(s.hubRepo(), "blobs", id)
}

// Snapshot paths retain the repository tree, including tokenizer-compat.
// Also look for content-addressed LFS weights shared with another revision.
// Size is a hint for the UI. Install always hashes the contents.
func (s snapshot) cached(hub *os.Root, f file) string {
	if hub != nil {
		for _, name := range []string{s.snapshotPath(f), s.blobPath(f.sha)} {
			if st, err := hub.Stat(name); err == nil && st.Mode().IsRegular() && st.Size() == f.size {
				return name
			}
		}
	}
	return ""
}

// The pinned repositories use LFS for weights and large tokenizers.
// Small Git files are keyed by their Git blob ID, not their raw checksum.
func (f file) blobID(root *os.Root) (string, error) {
	if f.size > 10_000_000 || strings.HasSuffix(f.path, ".safetensors") || strings.HasSuffix(f.path, ".pt") {
		return f.sha, nil
	}
	r, err := root.Open(filepath.FromSlash(f.name))
	if err != nil {
		return "", err
	}
	defer r.Close()
	h := sha1.New()
	fmt.Fprintf(h, "blob %d\x00", f.size)
	if _, err := io.Copy(h, r); err != nil {
		return "", err
	}
	return fmt.Sprintf("%x", h.Sum(nil)), nil
}

// Publish only verified, complete files. Never replace an existing shared
// cache entry or advance refs/main for a pinned revision.
func (m *Manager) publish(ctx context.Context, s snapshot, f file, stage, hub *os.Root) error {
	name := s.snapshotPath(f)
	if _, err := hub.Lstat(name); err == nil {
		return nil
	}
	src := filepath.FromSlash(f.name)
	if !m.hub.noLinks {
		id, err := f.blobID(stage)
		if err != nil {
			return err
		}
		blob := s.blobPath(id)
		err = linkOrCopy(ctx, stage, src, hub, blob, true)
		if errors.Is(err, os.ErrExist) {
			// A different downloader may have published the same blob.
			// Never attach a new revision to corrupt data.
			local, localErr := stage.Stat(src)
			shared, sharedErr := hub.Stat(blob)
			if localErr != nil || sharedErr != nil || !os.SameFile(local, shared) {
				if err = verify(ctx, hub, blob, f, sha256.New()); err != nil {
					return err
				}
			}
		} else if err != nil {
			return err
		}
		parent := filepath.Dir(name)
		if err := hub.MkdirAll(parent, 0o755); err != nil {
			return err
		}
		rel, err := filepath.Rel(parent, blob)
		if err != nil {
			return err
		}
		if err := hub.Symlink(rel, name); err == nil || errors.Is(err, os.ErrExist) {
			return nil
		}
		// Windows can require extra privileges to create symlinks.
	}
	return linkOrCopy(ctx, stage, src, hub, name, true)
}

// Wingman's published tree consists of regular files. Hard links share the
// data but remain usable if a different client evicts its Hub snapshot.
// For separate volumes copy into a temporary file before publishing.
func linkOrCopy(ctx context.Context, from *os.Root, source string, to *os.Root, dest string, publish bool) error {
	st, err := from.Stat(source)
	if err != nil {
		return err
	}
	if !st.Mode().IsRegular() {
		return errors.New("expected a regular model file")
	}
	dir := filepath.Dir(dest)
	if err := to.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	resolved, err := filepath.EvalSymlinks(filepath.Join(from.Name(), source))
	if err != nil {
		return err
	}
	if err := os.Link(resolved, filepath.Join(to.Name(), dest)); err == nil {
		if linked, err := to.Lstat(dest); err == nil && os.SameFile(st, linked) {
			return nil
		}
		to.Remove(dest)
		return errors.New("file changed while linking")
	} else if errors.Is(err, os.ErrExist) {
		return err
	}
	in, err := from.Open(source)
	if err != nil {
		return err
	}
	defer in.Close()
	// Cache readers must only see complete blobs. In our private stage
	// the destination is already temporary and recoverable on restart.
	tmp := dest
	if publish {
		tmp = filepath.Join(dir, ".wingman-"+rand.Text())
	}
	out, err := to.OpenFile(tmp, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	if publish {
		defer to.Remove(tmp)
	}
	n, err := io.Copy(out, contextReader{ctx, in})
	if err := errors.Join(err, out.Close()); err != nil {
		return err
	}
	if n != st.Size() {
		return io.ErrUnexpectedEOF
	}
	if !publish {
		return nil
	}
	if err := to.Link(tmp, dest); err == nil || errors.Is(err, os.ErrExist) {
		return err
	}
	if _, err := to.Lstat(dest); !errors.Is(err, os.ErrNotExist) {
		return os.ErrExist
	}
	return to.Rename(tmp, dest)
}

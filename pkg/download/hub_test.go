//go:build go1.25

package download

import (
	"context"
	"crypto/sha256"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestHubEnvironment(t *testing.T) {
	for _, name := range []string{"HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "HF_TOKEN_PATH", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_DISABLE_IMPLICIT_TOKEN", "XDG_CACHE_HOME"} {
		t.Setenv(name, "")
	}
	home, _ := os.UserHomeDir()
	t.Setenv("HF_DATASETS_CACHE", t.TempDir())
	if got := hubEnvironment().dir; got != filepath.Join(home, ".cache", "huggingface", "hub") {
		t.Fatal(got)
	}
	base := t.TempDir()
	t.Setenv("XDG_CACHE_HOME", base)
	if got := hubEnvironment().dir; got != filepath.Join(base, "huggingface", "hub") {
		t.Fatal(got)
	}
	t.Setenv("HF_HOME", base)
	if h := hubEnvironment(); h.dir != filepath.Join(base, "hub") || h.tokenPath != filepath.Join(base, "token") {
		t.Fatal(h)
	}
	t.Setenv("HUGGINGFACE_HUB_CACHE", base)
	if got := hubEnvironment().dir; got != base {
		t.Fatal(got)
	}
	t.Setenv("HF_HUB_CACHE", "~/weights")
	t.Setenv("HF_HUB_OFFLINE", "YeS")
	t.Setenv("HF_HUB_DISABLE_SYMLINKS", "ON")
	t.Setenv("HF_HUB_DOWNLOAD_TIMEOUT", "73")
	tokenFile := filepath.Join(base, "other-token")
	t.Setenv("HF_TOKEN_PATH", tokenFile)
	if err := os.WriteFile(tokenFile, []byte("file-token\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	h := hubEnvironment()
	if h.dir != filepath.Join(home, "weights") || !h.offline || !h.noLinks || h.timeout != 73*time.Second {
		t.Fatal(h)
	}
	request := func(host, want string) *http.Request {
		r := httptest.NewRequest("GET", host+"/file", nil)
		h.authorize(r)
		if r.Header.Get("Authorization") != want {
			t.Fatalf("wrong credentials for %s", host)
		}
		return r
	}
	request(hubURL, "Bearer file-token")
	t.Setenv("HF_TOKEN", "env-token")
	req := request(hubURL, "Bearer env-token")
	request("http://huggingface.co", "")
	request("https://mirror.example.com", "")
	redirect := req.Clone(t.Context())
	redirect.URL, _ = url.Parse("https://cdn.huggingface.co/signed")
	if hubRedirect(redirect, []*http.Request{req}) != nil || redirect.Header.Get("Authorization") != "" {
		t.Fatal("token forwarded to another host")
	}
	t.Setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "true")
	request(hubURL, "")
}

func TestHubSnapshotReuse(t *testing.T) {
	for _, noLinks := range []bool{false, true} {
		t.Run(fmt.Sprint("disable_symlinks=", noLinks), func(t *testing.T) {
			s := smallSnapshot(t)
			t.Setenv("HF_HUB_DISABLE_SYMLINKS", fmt.Sprint(noLinks))
			s.files[0].path = "tokenizer-compat/model_index.json"
			s.files[1].path = "vae/weights.safetensors"
			var requests atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				requests.Add(1)
				switch {
				case strings.HasSuffix(r.URL.Path, "/tokenizer-compat/model_index.json"):
					fmt.Fprint(w, "{}")
				case strings.HasSuffix(r.URL.Path, "/vae/weights.safetensors"):
					fmt.Fprint(w, "abcdef")
				default:
					http.NotFound(w, r)
				}
			}))
			defer srv.Close()
			t.Setenv("HF_ENDPOINT", srv.URL+"/")
			m := New(t.TempDir(), nil)
			defer m.Close()
			m.snapshots = []snapshot{s}
			if err := m.install(t.Context(), s, nil); err != nil {
				t.Fatal(err)
			}
			snapDir := filepath.Join(m.hub.dir, "models--Qwen--Qwen-Image-test", "snapshots", "revision")
			config := filepath.Join(snapDir, "tokenizer-compat", "model_index.json")
			if got, err := os.ReadFile(config); err != nil || string(got) != "{}" {
				t.Fatalf("Hub config: %q %v", got, err)
			}
			if !noLinks {
				if link, err := os.Readlink(config); err == nil && (filepath.IsAbs(link) || filepath.Base(link) != "9e26dfeeb6e641a33dae4961196235bdb965b21b") {
					t.Fatalf("unexpected Git blob link %s", link)
				}
				if got, err := os.ReadFile(filepath.Join(m.hub.dir, s.blobPath(s.files[1].sha))); err != nil || string(got) != "abcdef" {
					t.Fatalf("missing LFS blob: %q %v", got, err)
				}
			} else if st, err := os.Lstat(config); err != nil || !st.Mode().IsRegular() {
				t.Fatal("unexpected symlink")
			}
			if err := m.Remove(s.id(), os.RemoveAll); err != nil {
				t.Fatal(err)
			}
			t.Setenv("HF_HUB_OFFLINE", "1")
			offline := New(t.TempDir(), nil)
			defer offline.Close()
			offline.snapshots = []snapshot{s}
			if got := offline.List()[0]; got.CachedBytes != got.Size || !got.Offline || got.State != "available" {
				t.Fatalf("cache not detected: %+v", got)
			}
			if err := offline.install(t.Context(), s, nil); err != nil || requests.Load() != 2 {
				t.Fatalf("offline install: %v, requests=%d", err, requests.Load())
			}
			if err := os.RemoveAll(m.hub.dir); err != nil {
				t.Fatal(err)
			}
			if _, err := offline.InstalledPath(s.id()); err != nil {
				t.Fatalf("cache eviction broke the local install: %v", err)
			}
		})
	}
}

func TestHubOfflineVerifiesAndConfinesCache(t *testing.T) {
	s := smallSnapshot(t)
	s.files, s.size = s.files[1:], 6
	t.Setenv("HF_HUB_OFFLINE", "true")
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { t.Error("offline request") }))
	defer srv.Close()
	m := New(t.TempDir(), nil)
	defer m.Close()
	m.snapshots, m.baseURL = []snapshot{s}, srv.URL
	blob := filepath.Join(m.hub.dir, s.blobPath(s.files[0].sha))
	if err := os.MkdirAll(filepath.Dir(blob), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := m.install(t.Context(), s, nil); err == nil || !strings.Contains(err.Error(), "HF_HUB_OFFLINE") {
		t.Fatalf("missing: %v", err)
	}
	if err := os.WriteFile(blob, []byte("broken"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := m.install(t.Context(), s, nil); err == nil || !strings.Contains(err.Error(), "SHA-256") {
		t.Fatalf("corrupt: %v", err)
	}
	if got, _ := os.ReadFile(blob); string(got) != "broken" {
		t.Fatal("corrupt shared blob was changed")
	}
	if err := os.Remove(blob); err != nil {
		t.Fatal(err)
	}
	external := filepath.Join(t.TempDir(), "weights")
	if err := os.WriteFile(external, []byte("abcdef"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(external, blob); err == nil {
		if m.List()[0].CachedBytes != 0 || m.install(t.Context(), s, nil) == nil {
			t.Fatal("accepted an external link in the cache")
		}
		if err := os.Remove(blob); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(blob, []byte("abcdef"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := m.install(t.Context(), s, nil); err != nil {
		t.Fatalf("valid blob from another revision: %v", err)
	}
}

func TestDroppedTransferRetriesAtCorrectOffset(t *testing.T) {
	s := smallSnapshot(t)
	s.files, s.size = s.files[1:], 6
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch calls.Add(1) {
		case 1:
			w.Header().Set("Content-Length", "6")
			fmt.Fprint(w, "abc")
		case 2:
			if r.Header.Get("Range") != "bytes=3-" {
				t.Error("wrong retry offset")
			}
			w.Header().Set("Content-Range", "bytes 3-5/6")
			w.WriteHeader(http.StatusPartialContent)
			fmt.Fprint(w, "def")
		default:
			t.Error("too many attempts")
		}
	}))
	defer srv.Close()
	m := New(t.TempDir(), nil)
	defer m.Close()
	m.baseURL = srv.URL
	if err := m.install(t.Context(), s, nil); err != nil || calls.Load() != 2 {
		t.Fatalf("retry failed: %v (%d calls)", err, calls.Load())
	}
}

func TestBoundedDownloadsAndCancellation(t *testing.T) {
	s := smallSnapshot(t)
	s.files = nil
	for i := range 10 {
		name := fmt.Sprintf("shard-%d", i)
		s.files = append(s.files, file{path: name, name: name, size: 1, sha: fmt.Sprintf("%x", sha256.Sum256([]byte("x")))})
	}
	var active, peak atomic.Int32
	started := make(chan struct{}, 10)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := active.Add(1)
		defer active.Add(-1)
		for old := peak.Load(); n > old && !peak.CompareAndSwap(old, n); old = peak.Load() {
		}
		started <- struct{}{}
		<-r.Context().Done()
	}))
	defer srv.Close()
	m := New(t.TempDir(), nil)
	defer m.Close()
	m.baseURL = srv.URL
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- m.install(ctx, s, nil) }()
	for range 4 {
		select {
		case <-started:
		case <-ctx.Done():
			t.Fatal("did not start concurrent downloads")
		}
	}
	cancel()
	if err := <-done; err == nil || peak.Load() != 4 {
		t.Fatalf("cancel: %v, peak: %d", err, peak.Load())
	}
}

func TestResumeLeavesSharedPartialUntouched(t *testing.T) {
	s := smallSnapshot(t)
	f := s.files[1]
	s.files, s.size = []file{f}, f.size
	dir := t.TempDir()
	stage := filepath.Join(dir, s.staging(), f.name)
	if err := os.MkdirAll(filepath.Dir(stage), 0o700); err != nil {
		t.Fatal(err)
	}
	original := filepath.Join(dir, "another-file")
	if err := os.WriteFile(original, []byte("ab"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Link(original, stage); err != nil {
		t.Skip(err)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Range") != "" {
			t.Error("resuming a shared file")
		}
		fmt.Fprint(w, "abcdef")
	}))
	defer srv.Close()
	m := New(dir, nil)
	defer m.Close()
	m.baseURL = srv.URL
	if err := m.install(t.Context(), s, nil); err != nil {
		t.Fatal(err)
	}
	if data, err := os.ReadFile(original); err != nil || string(data) != "ab" {
		t.Fatalf("changed shared file: %q, %v", data, err)
	}
}

func TestCacheReplacesPartialOnlyAfterVerification(t *testing.T) {
	s := smallSnapshot(t)
	f := s.files[1]
	s.files, s.size = []file{f}, f.size
	t.Setenv("HF_HUB_OFFLINE", "1")
	m := New(t.TempDir(), nil)
	defer m.Close()
	path := filepath.Join(m.dir, s.staging(), f.name)
	cache := filepath.Join(m.hub.dir, s.snapshotPath(f))
	for name, data := range map[string]string{path: "ab", cache: "broken"} {
		if err := os.MkdirAll(filepath.Dir(name), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(name, []byte(data), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if err := m.install(t.Context(), s, nil); err == nil {
		t.Fatal("installed corrupt cache entry")
	}
	if data, err := os.ReadFile(path); err != nil || string(data) != "ab" {
		t.Fatalf("lost partial: %q, %v", data, err)
	}
	if err := os.WriteFile(cache, []byte("abcdef"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := m.install(t.Context(), s, nil); err != nil {
		t.Fatal(err)
	}
}

func TestRecoverInterruptedCacheCopy(t *testing.T) {
	for _, data := range []string{"abc", "abcdef"} {
		t.Run(fmt.Sprint("staged=", len(data)), func(t *testing.T) {
			s := smallSnapshot(t)
			f := s.files[1]
			s.files, s.size = []file{f}, f.size
			t.Setenv("HF_HUB_OFFLINE", "1")
			m := New(t.TempDir(), nil)
			defer m.Close()
			m.snapshots = []snapshot{s}
			files := map[string]string{filepath.Join(m.dir, s.staging(), f.pendingCache()): data}
			// A complete staged copy must survive eviction of the original.
			if len(data) < 6 {
				files[filepath.Join(m.hub.dir, s.snapshotPath(f))] = "abcdef"
			}
			for name, content := range files {
				if err := os.MkdirAll(filepath.Dir(name), 0700); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(name, []byte(content), 0600); err != nil {
					t.Fatal(err)
				}
			}
			if model := m.List()[0]; model.CachedBytes != f.size || model.State != "paused" {
				t.Fatalf("missing recovery action: %+v", model)
			}
			if err := m.install(t.Context(), s, nil); err != nil {
				t.Fatal(err)
			}
			if got, err := os.ReadFile(filepath.Join(m.dir, s.id(), f.name)); err != nil || string(got) != "abcdef" {
				t.Fatalf("restored %q, %v", got, err)
			}
		})
	}
}

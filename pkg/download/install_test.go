//go:build go1.25

package download

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestInstallProgressAndResume(t *testing.T) {
	s := smallSnapshot(t)
	s.files, s.size = s.files[1:], 6
	dir := t.TempDir()
	out := filepath.Join(dir, s.id())
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch calls.Add(1) {
		case 1:
			fmt.Fprint(w, "abc")
			w.(http.Flusher).Flush()
			<-r.Context().Done()
		case 2:
			if r.Header.Get("Range") != "bytes=3-" {
				t.Errorf("range: %s", r.Header.Get("Range"))
			}
			w.Header().Set("Content-Range", "bytes 3-5/6")
			w.WriteHeader(http.StatusPartialContent)
			fmt.Fprint(w, "def")
		default:
			t.Error("unexpected network request")
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	t.Setenv("HF_ENDPOINT", srv.URL)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	var updates []int64
	progress := func(written, total int64) {
		updates = append(updates, written)
		if total != s.size {
			t.Errorf("total = %d", total)
		}
		if written == total && !s.matches(out) {
			t.Error("reported completion before publication")
		}
		if written == 3 && calls.Load() == 1 {
			cancel()
		}
	}
	if err := New(dir, nil).install(ctx, s, progress); !errors.Is(err, context.Canceled) {
		t.Fatalf("pause: %v", err)
	}
	if !slices.Equal(updates, []int64{0, 3}) {
		t.Fatal(updates)
	}
	if _, err := os.Lstat(out); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("published a partial download")
	}
	updates = nil
	if err := New(dir, nil).install(t.Context(), s, progress); err != nil {
		t.Fatal(err)
	}
	if calls.Load() != 2 || !slices.Equal(updates, []int64{0, 3, 6}) {
		t.Fatalf("calls %d, progress %v", calls.Load(), updates)
	}
	// An idempotent call verifies even a same-size installation, and
	// never reaches completion or rewrites a corrupt user file.
	updates = nil
	m := New(dir, nil)
	if err := m.install(t.Context(), s, progress); err != nil || !slices.Equal(updates, []int64{0, 6}) {
		t.Fatalf("installed: %v, %v", err, updates)
	}
	path := filepath.Join(out, s.files[0].name)
	if err := os.WriteFile(path, []byte("broken"), 0o600); err != nil {
		t.Fatal(err)
	}
	updates = nil
	if err := m.install(t.Context(), s, progress); !errors.Is(err, errChecksum) || slices.Contains(updates, s.size) {
		t.Fatalf("corrupt: %v, %v", err, updates)
	}
	if b, err := os.ReadFile(path); err != nil || string(b) != "broken" {
		t.Fatalf("modified existing file: %s %v", b, err)
	}
}

func TestInstallProgressAcrossFiles(t *testing.T) {
	s := smallSnapshot(t)
	dir := t.TempDir()
	stage := filepath.Join(dir, s.staging(), "vae")
	if err := os.MkdirAll(stage, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(stage, "weights"), []byte("ab"), 0o600); err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "weights") {
			if r.Header.Get("Range") != "bytes=2-" {
				t.Error("expected resume")
			}
			// Ignore Range. Bytes already reported must not be counted twice.
			fmt.Fprint(w, "abcdef")
		} else {
			fmt.Fprint(w, "{}")
		}
	}))
	defer srv.Close()
	t.Setenv("HF_ENDPOINT", srv.URL)
	for _, dest := range []string{dir, t.TempDir()} {
		var last int64 = -1
		var count int
		err := New(dest, nil).install(t.Context(), s, func(written, total int64) {
			if written <= last || written > total || total != 8 {
				t.Errorf("progress %d -> %d of %d", last, written, total)
			}
			last, count = written, count+1
		})
		if err != nil || last != 8 || count < 3 {
			t.Fatalf("last %d, count %d, err %v", last, count, err)
		}
		t.Setenv("HF_HUB_OFFLINE", "1")
	}
}

func TestInvalidContentRangeDoesNotChangePartial(t *testing.T) {
	s := smallSnapshot(t)
	s.files, s.size = s.files[1:], 6
	m := New(t.TempDir(), nil)
	stage := filepath.Join(m.dir, s.staging(), s.files[0].name)
	if err := os.MkdirAll(filepath.Dir(stage), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(stage, []byte("ab"), 0o600); err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Range", "bytes 1-5/6")
		w.WriteHeader(http.StatusPartialContent)
		fmt.Fprint(w, "bcdef")
	}))
	defer srv.Close()
	m.baseURL = srv.URL
	if err := m.install(t.Context(), s, nil); err == nil || !strings.Contains(err.Error(), "range") {
		t.Fatalf("incorrect range: %v", err)
	}
	if got, err := os.ReadFile(stage); err != nil || string(got) != "ab" {
		t.Fatalf("altered partial: %q %v", got, err)
	}
}

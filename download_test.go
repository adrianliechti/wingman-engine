//go:build go1.25

package engine

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/adrianliechti/wingman-engine/pkg/download"
)

func TestDownload(t *testing.T) {
	const id = "Mistral-Multimodal-Embed-1B"
	const repo = "mistralai/" + id
	defaultDir := t.TempDir()
	t.Setenv("WINGMAN_MODELS", defaultDir)
	t.Setenv("HF_HUB_CACHE", t.TempDir())
	t.Setenv("HF_HUB_OFFLINE", "1")
	ctx := t.Context()
	for _, unknown := range []string{"", "../" + id, "other/" + id} {
		if _, err := Download(ctx, unknown, DownloadOptions{}); !errors.Is(err, download.ErrUnknown) {
			t.Fatalf("accepted %q: %v", unknown, err)
		}
	}
	for _, name := range []string{id, repo} {
		target := defaultDir
		opts := DownloadOptions{}
		if name == repo {
			target = t.TempDir()
			opts.Dir = target
		}
		paused, cancel := context.WithCancel(ctx)
		opts.Progress = func(written, total int64) {
			if written != 0 || total != 2_500_370_633 {
				t.Errorf("unexpected catalog size: %d / %d", written, total)
			}
			cancel()
		}
		if _, err := Download(paused, name, opts); !errors.Is(err, context.Canceled) {
			t.Fatalf("cancel %q: %v", name, err)
		}
		cancel()
		// A pre-existing package is never replaced or mixed with a snapshot.
		dir := filepath.Join(target, id)
		if err := os.Mkdir(dir, 0o700); err != nil {
			t.Fatal(err)
		}
		manifest := filepath.Join(dir, "wingman.json")
		if err := os.WriteFile(manifest, []byte("{}"), 0o600); err != nil {
			t.Fatal(err)
		}
		opts.Progress = nil
		if _, err := Download(ctx, name, opts); err == nil {
			t.Fatal("accepted a package")
		}
		if entries, err := os.ReadDir(target); err != nil || len(entries) != 1 || entries[0].Name() != id {
			t.Fatalf("unexpected destination contents: %v %v", entries, err)
		}
	}
}

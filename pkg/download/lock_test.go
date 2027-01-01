//go:build go1.25 && (darwin || dragonfly || freebsd || illumos || linux || netbsd || openbsd || windows)

package download

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestInstallCannotSharePartialDirectory(t *testing.T) {
	s := smallSnapshot(t)
	dir := t.TempDir()
	stage := filepath.Join(dir, s.staging())
	if err := os.Mkdir(stage, 0o700); err != nil {
		t.Fatal(err)
	}
	other, err := lockStage(stage)
	if err != nil {
		t.Fatal(err)
	}
	defer other.Close()
	t.Setenv("HF_HUB_OFFLINE", "1")
	if err := New(dir, nil).install(t.Context(), s, nil); err == nil || !strings.Contains(err.Error(), "lock") {
		t.Fatalf("accepted a second writer: %v", err)
	}
	if files, err := os.ReadDir(stage); err != nil || len(files) != 0 {
		t.Fatalf("changed partial directory: %v, %v", files, err)
	}
}

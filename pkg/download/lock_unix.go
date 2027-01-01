//go:build go1.25 && (darwin || dragonfly || freebsd || illumos || linux || netbsd || openbsd)

package download

import (
	"os"
	"syscall"
)

// The directory is stable across restarts and has no lock file to clean up
// after a crash. Hold it through the final rename.
func lockStage(stage string) (*os.File, error) {
	dir, err := os.Open(stage)
	if err != nil {
		return nil, err
	}
	if err := syscall.Flock(int(dir.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		dir.Close()
		return nil, err
	}
	return dir, nil
}

//go:build go1.25 && !(darwin || dragonfly || freebsd || illumos || linux || netbsd || openbsd || windows)

package download

import "os"

// These platforms lack a portable exclusive directory lock.
func lockStage(stage string) (*os.File, error) { return os.Open(stage) }

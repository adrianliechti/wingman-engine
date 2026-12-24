//go:build darwin || linux

package engine

import (
	"fmt"
	"syscall"
)

func checkPackSpace(dir string, need int64) error {
	var st syscall.Statfs_t
	if err := syscall.Statfs(dir, &st); err != nil {
		return err
	}
	free := uint64(st.Bavail) * uint64(st.Bsize)
	if uint64(need) > free {
		return fmt.Errorf("insufficient space in %s: package needs %d bytes, %d available", dir, need, free)
	}
	return nil
}

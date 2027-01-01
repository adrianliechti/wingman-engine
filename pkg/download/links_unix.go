//go:build go1.25 && unix

package download

import (
	"os"
	"syscall"
)

func singleLink(f *os.File) (bool, error) {
	st, err := f.Stat()
	if err != nil {
		return false, err
	}
	return st.Sys().(*syscall.Stat_t).Nlink == 1, nil
}

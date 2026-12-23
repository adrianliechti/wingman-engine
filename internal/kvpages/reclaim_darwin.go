package kvpages

import (
	"syscall"
	"unsafe"
)

// MADV_DONTNEED is only a paging hint on Darwin. MADV_FREE allows the
// kernel to reclaim dirty anonymous pages without writing them to swap.
func discard(data []byte) bool {
	_, _, err := syscall.Syscall(syscall.SYS_MADVISE, uintptr(unsafe.Pointer(&data[0])), uintptr(len(data)), syscall.MADV_FREE)
	return err == 0
}

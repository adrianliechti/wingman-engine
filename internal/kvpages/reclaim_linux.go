package kvpages

import "syscall"

func discard(data []byte) bool { return syscall.Madvise(data, syscall.MADV_DONTNEED) == nil }

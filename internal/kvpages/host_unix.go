//go:build darwin || linux

package kvpages

import "syscall"

func reserve(bytes int) ([]byte, error) {
	return syscall.Mmap(-1, 0, bytes, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANON)
}

func release(data []byte) { _ = syscall.Munmap(data) }

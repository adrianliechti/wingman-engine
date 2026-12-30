//go:build !arm64 || !cgo

package dense

func BF16Rows(dst, x []float32, w []byte, rows, n, k int) bool { return false }

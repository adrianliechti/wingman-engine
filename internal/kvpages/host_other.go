//go:build !darwin && !linux

package kvpages

import "errors"

func reserve(int) ([]byte, error) {
	return nil, errors.New("paged KV requires Darwin or Linux")
}
func release([]byte)      {}
func discard([]byte) bool { return false }

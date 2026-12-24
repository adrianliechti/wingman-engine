//go:build (!darwin && !linux) || (!arm64 && !amd64)

package checkpoint

import "os"

func (*Weight) mapSource(*os.File, int64, int64, bool) bool { return false }

func (*Weight) mapCache(string, int) bool               { return false }
func validMapping(*os.File, int64, []byte, uint32) bool { return false }
func unmapCache([]byte)                                 {}

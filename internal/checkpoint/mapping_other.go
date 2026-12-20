//go:build (!darwin && !linux) || (!arm64 && !amd64)

package checkpoint

func (*Weight) mapCache(string, int) bool { return false }
func unmapCache([]byte)                   {}

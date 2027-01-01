//go:build go1.25 && !unix && !windows

package download

import "os"

// Without a link count, restart the file instead of appending to a shared inode.
func singleLink(*os.File) (bool, error) { return false, nil }

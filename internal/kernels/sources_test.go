package kernels

import (
	"io/fs"
	"testing"
)

func TestSourceOrder(t *testing.T) {
	paths, err := sourcePaths()
	if err != nil {
		t.Fatal(err)
	}
	seen := make(map[string]bool)
	for _, path := range paths {
		if seen[path] {
			t.Errorf("duplicate kernel source %q", path)
		}
		seen[path] = true
	}
	for _, pattern := range []string{"*/*.inc", "*/*.metal"} {
		matches, err := fs.Glob(files, pattern)
		if err != nil {
			t.Fatal(err)
		}
		for _, path := range matches {
			if !seen[path] {
				t.Errorf("%s is missing from the compilation order", path)
			}
		}
	}
	if _, err := MetalSource(); err != nil {
		t.Fatal(err)
	}
}

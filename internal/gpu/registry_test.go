package gpu

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// Run even on CPU-only builds. Commands and specializations must agree
// with their source family, and each entry point needs one registry row.
func TestKernelRegistry(t *testing.T) {
	entry := regexp.MustCompile(`^WM_(?:OP|METAL)\(([A-Z0-9_]+),\s*(wm_[a-z0-9_]+),`)
	registered := make(map[string]string)
	for _, registry := range []string{"ops.def", "metal.def"} {
		t.Run(registry, func(t *testing.T) {
			declared := kernelDeclarations(t, registry == "metal.def")
			data, err := os.ReadFile(registry)
			if err != nil {
				t.Fatal(err)
			}
			for i, line := range strings.Split(string(data), "\n") {
				line = strings.TrimSpace(line)
				if line == "" || strings.HasPrefix(line, "//") {
					continue
				}
				m := entry.FindStringSubmatch(line)
				if m == nil {
					t.Fatalf("invalid entry on line %d: %s", i+1, line)
				}
				id, fn := m[1], m[2]
				if fn != "wm_"+strings.ToLower(id) {
					t.Errorf("%s and %s disagree", id, fn)
				}
				if other := registered[id]; other != "" {
					t.Errorf("%s already registered in %s", id, other)
				}
				registered[id] = registry
				if declared[fn] == "" {
					t.Errorf("missing implementation of %s", fn)
				}
				delete(declared, fn)
			}
			for fn, path := range declared {
				t.Errorf("%s: %s is unregistered", path, fn)
			}
		})
	}
}

func kernelDeclarations(t *testing.T, metal bool) map[string]string {
	t.Helper()
	// A shared .inc can also declare Metal entry points for operations
	// outside the graph, such as sampling. Classify by declaration.
	decl := regexp.MustCompile(`(?m)^(?:kernel void |WM_[A-Z_]+\()(wm_[a-z0-9_]+)`)
	files, err := filepath.Glob(filepath.Join("..", "kernels", "*", "*.*"))
	if err != nil {
		t.Fatal(err)
	}
	declared := make(map[string]string)
	for _, path := range files {
		if ext := filepath.Ext(path); ext != ".inc" && ext != ".metal" {
			continue
		}
		src, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		family := filepath.Base(filepath.Dir(path))
		for _, m := range decl.FindAllStringSubmatch(string(src), -1) {
			if (filepath.Ext(path) == ".metal" || strings.HasPrefix(m[0], "kernel void ")) != metal {
				continue
			}
			fn := m[1]
			if !strings.HasPrefix(fn, "wm_"+family+"_") {
				t.Errorf("%s: %s has the wrong family", path, fn)
			}
			if other := declared[fn]; other != "" {
				t.Errorf("%s appears in %s and %s", fn, path, other)
			}
			declared[fn] = path
		}
	}
	return declared
}

// Detect missing or repeated CUDA specializations even on hosts without nvcc.
func TestCUDAIncludes(t *testing.T) {
	src, err := os.ReadFile("cuda.cu")
	if err != nil {
		t.Fatal(err)
	}
	files, err := filepath.Glob(filepath.Join("..", "kernels", "*", "*.cuh"))
	if err != nil {
		t.Fatal(err)
	}
	for _, path := range files {
		include := `#include "` + filepath.ToSlash(path) + `"`
		if n := strings.Count(string(src), include); n != 1 {
			t.Errorf("cuda.cu includes %s %d times, want once", path, n)
		}
	}
}

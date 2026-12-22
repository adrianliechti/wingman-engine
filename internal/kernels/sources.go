// Package kernels assembles the native sources used by the Metal compiler.
package kernels

import (
	"embed"
	"fmt"
	"strings"
)

// portable.h is also included directly by CUDA and the scalar harness.
// Metal compiles a single string and needs the same files in the same order.
//
//go:embed portable.h common/*.h */*.inc metal.sources */*.metal
var files embed.FS

func sourcePaths() ([]string, error) {
	portable, err := files.ReadFile("portable.h")
	if err != nil {
		return nil, err
	}
	paths := []string{"common/params.h"}
	for _, line := range strings.Split(string(portable), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "//") {
			continue
		}
		path, ok := strings.CutPrefix(line, "#include \"")
		if !ok || !strings.HasSuffix(path, "\"") {
			return nil, fmt.Errorf("invalid portable.h entry %q", line)
		}
		paths = append(paths, strings.TrimSuffix(path, "\""))
	}
	metal, err := files.ReadFile("metal.sources")
	if err != nil {
		return nil, err
	}
	return append(paths, strings.Fields(string(metal))...), nil
}

// MetalSource builds the translation unit for the device and the offline tests.
func MetalSource() (string, error) {
	paths, err := sourcePaths()
	if err != nil {
		return "", err
	}
	var src strings.Builder
	for _, path := range paths {
		data, err := files.ReadFile(path)
		if err != nil {
			return "", err
		}
		src.Write(data)
		src.WriteByte('\n')
	}
	return src.String(), nil
}

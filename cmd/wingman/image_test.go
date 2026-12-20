package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestImageFailurePreservesOutput(t *testing.T) {
	dir := t.TempDir()
	out := filepath.Join(dir, "image.png")
	if err := os.WriteFile(out, []byte("existing"), 0600); err != nil {
		t.Fatal(err)
	}
	for _, args := range [][]string{
		{"-model", dir, "-prompt", "cat", "-output", out},
		{"-prompt", "cat", "-output", out, "-height", "-1"},
		{"-prompt", "cat", "-output", "bad.jpg"},
		{"-output", out},
	} {
		if err := run("image", args); err == nil {
			t.Fatal(args)
		}
	}
	files, err := os.ReadDir(dir)
	if err != nil || len(files) != 1 {
		t.Fatal(files, err)
	}
	if data, err := os.ReadFile(out); err != nil || string(data) != "existing" {
		t.Fatal(string(data), err)
	}
}

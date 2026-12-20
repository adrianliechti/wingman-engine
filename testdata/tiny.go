// Run with go run ./testdata/tiny.go <new-directory> for a local smoke test.
package main

import (
	"log"
	"os"
	"path/filepath"

	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

func main() {
	if len(os.Args) != 2 {
		log.Fatal("expected a new directory name")
	}
	if err := os.MkdirAll(filepath.Dir(os.Args[1]), 0755); err != nil {
		log.Fatal(err)
	}
	if err := os.Mkdir(os.Args[1], 0755); err != nil {
		log.Fatal(err)
	}
	if err := testmodel.Write(os.Args[1]); err != nil {
		log.Fatal(err)
	}
}

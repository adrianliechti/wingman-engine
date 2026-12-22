// Print the same Metal source that the runtime compiles for a device.
package main

import (
	"io"
	"log"
	"os"

	"github.com/adrianliechti/wingman-engine/internal/kernels"
)

func main() {
	src, err := kernels.MetalSource()
	if err != nil {
		log.Fatal(err)
	}
	if _, err := io.WriteString(os.Stdout, src); err != nil {
		log.Fatal(err)
	}
}

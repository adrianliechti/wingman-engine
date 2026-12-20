//go:build !cgo || (!kerneltest && !darwin && !(linux && cuda))

package engine

import (
	"errors"

	"github.com/adrianliechti/wingman-engine/internal/graph"
)

func newGPU(*graph.Program, Options) (runner, error) {
	return nil, errors.New("GPU support requires cgo and a platform build with task gpu")
}

//go:build !cgo || (!kerneltest && !darwin && !(linux && cuda))

package engine

import (
	"context"
	"errors"

	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/jina"
	"github.com/adrianliechti/wingman-engine/internal/qwenimage"
)

func newGPU(*graph.Program, Options) (runner, error) {
	return nil, errors.New("GPU support requires cgo and a platform build with task gpu")
}

func newImageGPU(context.Context, string, int) (qwenimage.Device, error) {
	return nil, errors.New("image GPU support requires cgo and a platform build with task gpu")
}

func newJinaGPU(string) (jina.Device, error) {
	return nil, errors.New("Jina GPU support requires cgo and a platform build with task gpu")
}

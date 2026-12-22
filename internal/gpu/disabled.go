//go:build !cgo || (!kerneltest && !darwin && !(linux && cuda))

package gpu

import (
	"context"
	"errors"

	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/jina"
	"github.com/adrianliechti/wingman-engine/internal/qwenimage"
)

func New(*graph.Program, Options) (graph.Executor, error) {
	return nil, errors.New("GPU support requires cgo and a platform build with task gpu")
}

func NewImageDevice(context.Context, string, int) (qwenimage.Device, error) {
	return nil, errors.New("image GPU support requires cgo and a platform build with task gpu")
}

func NewEncoderDevice(string) (jina.Device, error) {
	return nil, errors.New("encoder GPU support requires cgo and a platform build with task gpu")
}

//go:build go1.25

package engine

import (
	"context"

	"github.com/adrianliechti/wingman-engine/pkg/download"
)

// DownloadOptions controls installation of a pinned Hugging Face snapshot.
type DownloadOptions struct {
	Dir string // parent directory for models, defaults to ModelsDir()

	// Progress receives serialized updates across all files, including
	// resumed and cached bytes. Only a verified install reaches total.
	Progress func(written, total int64)
}

// Download installs a snapshot by name or full repository ID and returns
// its local path for Open. Cancel ctx to pause, then call Download again
// to resume. An existing installation is verified without modifying it.
func Download(ctx context.Context, name string, opts DownloadOptions) (string, error) {
	if opts.Dir == "" {
		dir, err := ModelsDir()
		if err != nil {
			return "", err
		}
		opts.Dir = dir
	}
	return download.Install(ctx, opts.Dir, name, opts.Progress)
}

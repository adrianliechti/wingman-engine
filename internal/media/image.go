// Package media decodes user-supplied images for the CLI and server.
package media

import (
	"fmt"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"io"
)

// Decode checks dimensions before allocating pixel storage. Charge the
// decoded size against a shared budget across the entire conversation.
func Decode(r io.ReadSeeker, pixels *int) (image.Image, error) {
	c, _, err := image.DecodeConfig(r)
	if err != nil {
		return nil, fmt.Errorf("invalid image: %w", err)
	}
	if c.Width < 1 || c.Height < 1 || c.Width > 32768 || c.Height > 32768 || c.Width > *pixels/c.Height {
		return nil, fmt.Errorf("image exceeds pixel budget")
	}
	*pixels -= c.Width * c.Height
	if _, err := r.Seek(0, io.SeekStart); err != nil {
		return nil, err
	}
	img, _, err := image.Decode(r)
	return img, err
}

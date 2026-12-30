// Package model defines the operations and data shared by local models.
package model

// Model owns the resources of a single loaded checkpoint. The engine
// serializes requests and calls Close once after the last request returns.
type Model interface {
	Close()
}

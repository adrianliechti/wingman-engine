package engine

import (
	"os"
	"path/filepath"
)

// DefaultModel is the local snapshot used when no model is specified.
const DefaultModel = "Qwen4-35B-A3B"

// HomeDir returns WINGMAN_HOME or ~/.wingman without creating it.
func HomeDir() (string, error) {
	if home := os.Getenv("WINGMAN_HOME"); home != "" {
		return filepath.Clean(home), nil
	}
	user, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(user, ".wingman"), nil
}

// ModelsDir returns the shared snapshot directory without creating it.
// WINGMAN_MODELS overrides WINGMAN_HOME/models and ~/.wingman/models.
func ModelsDir() (string, error) {
	if root := os.Getenv("WINGMAN_MODELS"); root != "" {
		return filepath.Clean(root), nil
	}
	home, err := HomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, "models"), nil
}

// WeightsDir returns the default packed weight cache. WINGMAN_MODELS
// only relocates snapshots. Options.CacheDir can override this directory.
func WeightsDir() (string, error) {
	home, err := HomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, "cache", "weights"), nil
}

// ModelPath resolves a snapshot name under ModelsDir. Empty selects
// DefaultModel. Paths such as ./my-model and /data/my-model are explicit.
func ModelPath(name string) (string, error) {
	if name == "" {
		name = DefaultModel
	}
	if name == "." || name == ".." || filepath.IsAbs(name) || filepath.Base(name) != name {
		return name, nil
	}
	root, err := ModelsDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(root, name), nil
}

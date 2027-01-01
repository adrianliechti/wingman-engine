//go:build go1.25

package download

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

// Model describes a pinned release and its current local installation.
type Model struct {
	ID          string `json:"id"`
	Repo        string `json:"repo"`
	Task        string `json:"task"`
	Size        int64  `json:"size"`
	Bytes       int64  `json:"bytes"`
	CachedBytes int64  `json:"cached_bytes,omitempty"` // bytes still needed that appear in the Hub cache
	Offline     bool   `json:"offline,omitempty"`
	State       string `json:"state"` // available, downloading, paused, failed, installed, external, blocked
	Error       string `json:"error,omitempty"`

	// Approximate smaller weight layouts before the model is installed.
	WeightBytes    int64 `json:"weight_bytes,omitempty"`
	GPUWeightBytes int64 `json:"gpu_weight_bytes,omitempty"` // diffusion packing
}

// Manager installs one snapshot at a time in the background. Its methods are safe for concurrent use.
type Manager struct {
	dir       string
	snapshots []snapshot
	client    *http.Client
	baseURL   string
	hub       hubSettings
	onInstall func()

	mu       sync.Mutex
	active   string
	cancel   context.CancelFunc
	done     chan struct{}
	closed   bool
	failures map[string]string
}

// New creates a manager for a models directory. The optional onInstall
// callback runs after publication and before the download becomes inactive.
func New(dir string, onInstall func()) *Manager {
	return &Manager{
		dir: dir, snapshots: catalog(), onInstall: onInstall, failures: make(map[string]string),
		baseURL: cmp.Or(os.Getenv("HF_ENDPOINT"), hubURL), hub: hubEnvironment(),
		client: &http.Client{CheckRedirect: hubRedirect},
	}
}

// List reports available releases, local progress and estimated cache hits.
// Installation always verifies the content of cached files.
func (m *Manager) List() []Model {
	m.mu.Lock()
	defer m.mu.Unlock()
	hub, _ := os.OpenRoot(m.hub.dir)
	if hub != nil {
		defer hub.Close()
	}
	var result []Model
	for _, s := range m.snapshots {
		id := s.id()
		model := Model{ID: id, Repo: s.repo, Task: s.task(), Size: s.size, State: "available", Offline: m.hub.offline}
		model.WeightBytes, model.GPUWeightBytes = s.weightSizes()
		dir := filepath.Join(m.dir, id)
		if _, err := os.Lstat(dir); err == nil {
			if s.matches(dir) {
				model.State = "installed"
				model.Bytes = model.Size
			} else {
				model.State = "external"
			}
		} else if m.active == id {
			model.State = "downloading"
		} else if msg := m.failures[id]; msg != "" {
			model.State, model.Error = "failed", msg
		} else if m.needsBase(id) {
			model.State = "blocked"
		}
		if model.State != "installed" && model.State != "external" {
			stage := filepath.Join(m.dir, s.staging())
			info, err := os.Lstat(stage)
			partial := err == nil && info.IsDir()
			for _, f := range s.files {
				var n int64
				if partial {
					if st, err := os.Lstat(filepath.Join(stage, f.name)); err == nil && st.Mode().IsRegular() {
						n = min(st.Size(), f.size)
						model.Bytes += n
					}
				}
				if n < f.size && s.cached(hub, f) != "" {
					model.CachedBytes += f.size - n
				} else if n < f.size && partial {
					if st, err := os.Lstat(filepath.Join(stage, f.pendingCache())); err == nil && st.Mode().IsRegular() && st.Size() == f.size {
						model.CachedBytes += f.size - n
					}
				}
			}
			if partial && model.State == "available" {
				model.State = "paused"
			}
		}
		result = append(result, model)
	}
	return result
}

func (m *Manager) needsBase(id string) bool {
	base, assistant := strings.CutSuffix(id, "-assistant")
	if !assistant {
		return false
	}
	info, err := os.Stat(filepath.Join(m.dir, base, "config.json"))
	return err != nil || !info.Mode().IsRegular()
}

// ErrUnknown indicates an ID or repository outside the pinned catalog.
var ErrUnknown = errors.New("unknown model")

// Active reports whether a download is running or stopping.
func (m *Manager) Active() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.active != ""
}

// Start starts or resumes a background download by catalog ID. Use List to track its result.
func (m *Manager) Start(id string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return errors.New("downloader is shutting down")
	}
	if m.active != "" {
		return errors.New("a download is already running")
	}
	for _, s := range m.snapshots {
		if s.id() != id {
			continue
		}
		if err := m.checkDestination(id); err != nil {
			return err
		}
		if m.needsBase(id) {
			return errors.New("download the matching Muse model first")
		}
		ctx, cancel := context.WithCancel(context.Background())
		done := make(chan struct{})
		m.active, m.cancel, m.done = id, cancel, done
		delete(m.failures, id)
		go func() {
			defer close(done)
			defer cancel()
			err := m.install(ctx, s, nil)
			if err == nil && m.onInstall != nil {
				m.onInstall()
			}
			m.mu.Lock()
			defer m.mu.Unlock()
			if err != nil && !errors.Is(err, context.Canceled) {
				m.failures[id] = err.Error()
			}
			m.active, m.cancel = "", nil
		}()
		return nil
	}
	return ErrUnknown
}

func (m *Manager) checkDestination(id string) error {
	_, err := os.Lstat(filepath.Join(m.dir, id))
	if err == nil {
		return fmt.Errorf("the folder %s already exists", id)
	}
	if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return nil
}

// Pause requests cancellation. Partial files remain available for a later Start.
func (m *Manager) Pause(id string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.active != id || m.cancel == nil {
		return errors.New("download is not running")
	}
	m.cancel()
	return nil
}

// InstalledPath only resolves catalog IDs, never user-supplied paths.
func (m *Manager) InstalledPath(id string) (string, error) {
	for _, s := range m.snapshots {
		if s.id() != id {
			continue
		}
		dir := filepath.Join(m.dir, s.id())
		if !s.matches(dir) {
			return "", errors.New("the folder no longer matches this download. Manage it on disk instead")
		}
		return dir, nil
	}
	return "", ErrUnknown
}

// Remove serializes uninstalling with downloads. Recheck the files because
// the user may have changed them during confirmation or engine shutdown.
func (m *Manager) Remove(id string, trash func(string) error) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return errors.New("downloader is shutting down")
	}
	if m.active != "" {
		return errors.New("pause the current download first")
	}
	dir, err := m.InstalledPath(id)
	if err != nil {
		return err
	}
	if err := trash(dir); err != nil {
		return err
	}
	delete(m.failures, id)
	return nil
}

// Close stops any download, waits for it to finish and prevents further starts.
func (m *Manager) Close() {
	m.mu.Lock()
	m.closed = true
	if m.cancel != nil {
		m.cancel()
	}
	done := m.done
	m.mu.Unlock()
	if done != nil {
		<-done
	}
}

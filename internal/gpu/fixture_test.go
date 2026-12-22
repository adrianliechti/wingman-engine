//go:build cgo && (darwin || (linux && cuda) || kerneltest)

package gpu

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
	"github.com/adrianliechti/wingman-engine/pkg/model/muse"
	"github.com/adrianliechti/wingman-engine/pkg/model/qwen"
)

func fixture(t *testing.T, write func(string) error) ([]byte, *checkpoint.Snapshot) {
	t.Helper()
	dir := t.TempDir()
	if err := write(dir); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	snap, err := checkpoint.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	return data, snap
}

func qwenFixture(t *testing.T, write func(string) error) (graph.Config, *qwen.Config, *checkpoint.Snapshot) {
	t.Helper()
	data, snap := fixture(t, write)
	var header struct {
		Text json.RawMessage `json:"text_config"`
	}
	var c graph.Config
	var q qwen.Config
	if err := json.Unmarshal(data, &header); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(header.Text, &c); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(header.Text, &q); err != nil {
		t.Fatal(err)
	}
	c.Type, c.Intermediate, c.Theta = "qwen4_moe", q.ExpertWidth, q.Rope.Theta
	return c, &q, snap
}

func museFixture(t *testing.T) (graph.Config, *muse.Config, *checkpoint.Snapshot) {
	t.Helper()
	data, snap := fixture(t, testmodel.Muse)
	c, m, err := muse.Parse(data)
	if err != nil {
		t.Fatal(err)
	}
	return c, m, snap
}

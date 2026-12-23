package engine

import (
	"context"
	"encoding/binary"
	"image/color"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

func diskEngine(t *testing.T, dir string, opts Options) *Engine {
	t.Helper()
	e, err := Open(dir, opts)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(e.Close)
	return e
}

func diskRequest(t *testing.T, e *Engine, r Request, want int) Chunk {
	t.Helper()
	_, c, err := collect(e, r)
	if err != nil || c.CachedTokens != want || (want > 0) != (c.DiskReadBytes > 0) {
		t.Fatalf("expected %d from disk, got %+v, err %v", want, c, err)
	}
	return c
}

func TestSessionDisk(t *testing.T) { checkSessionDisk(t, "cpu") }

func TestGPUSessionDisk(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("run task test-gpu")
	}
	checkSessionDisk(t, backend)
}

func checkSessionDisk(t *testing.T, backend string) {
	dir := qFixture(t)
	o := Options{Backend: backend, SessionDiskBytes: 8 << 20, SessionCacheDir: filepath.Join(t.TempDir(), "history"), KVBits: 4, Checkpoints: 2}
	r := Request{Prompt: "review this file", MaxTokens: 4, Cache: CacheControl{Key: "../../private/session"}}
	a := diskEngine(t, dir, o)
	first := diskRequest(t, a, r, 0)
	saved := slices.Clone(a.promptLogits)
	file, _ := a.disk.file(r.Cache.Key)
	info, err := os.Stat(file)
	if err != nil || filepath.Dir(file) != o.SessionCacheDir || strings.Contains(file, "private") || info.Mode().Perm()&0077 != 0 || first.DiskWriteBytes != info.Size() || info.Size() != a.snapshotBytes(first.InputTokens) {
		t.Fatal("invalid file", file, info, err, first)
	}
	a.Close()
	o.Checkpoints = 1
	b := diskEngine(t, dir, o)
	retry := diskRequest(t, b, r, first.InputTokens)
	if a.Metrics().DiskWriteBytes != uint64(first.DiskWriteBytes) || b.Metrics().DiskReadBytes != uint64(retry.DiskReadBytes) {
		t.Fatal("disk metrics do not match usage")
	}
	if retry.DiskReadBytes != first.DiskWriteBytes || retry.DiskWriteBytes != 0 || !slices.Equal(saved, b.promptLogits) {
		t.Fatal(retry)
	}
	r.Prompt += " and give feedback"
	if _, c, err := collect(b, r); err != nil || c.CachedTokens != first.InputTokens || c.DiskReadBytes != 0 {
		t.Fatal(c, err)
	}
	want := slices.Clone(b.promptLogits)
	b.Close()
	// Recreate the shorter checkpoint, then extend it on a cold engine.
	r.Prompt = "review this file"
	c := diskEngine(t, dir, o)
	diskRequest(t, c, r, 0)
	c.Close()
	r.Prompt += " and give feedback"
	d := diskEngine(t, dir, o)
	diskRequest(t, d, r, first.InputTokens)
	if !slices.Equal(want, d.promptLogits) {
		t.Fatal("disk resume changed continuation logits")
	}
	d.Close()
	o.KVBits = 8
	diskRequest(t, diskEngine(t, dir, o), r, 0)
	o.KVBits = 4
	diskRequest(t, diskEngine(t, qFixture(t), o), r, 0)
}

func TestSessionDiskCorrupt(t *testing.T) {
	dir := qFixture(t)
	o := Options{SessionDiskBytes: 8 << 20, SessionCacheDir: t.TempDir()}
	r := Request{Prompt: "a review", MaxTokens: 5}
	a := diskEngine(t, dir, o)
	diskRequest(t, a, r, 0)
	want := slices.Clone(a.promptLogits)
	file, _ := a.disk.file("")
	a.Close()
	data, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	for _, pos := range []int{0, binary.Size(diskHeader{}) - 10, len(data) / 2, len(data) - 1, -1} {
		damaged := slices.Clone(data)
		if pos < 0 {
			damaged = damaged[:len(data)-1]
		} else {
			damaged[pos] ^= 0xff
		}
		if err := os.WriteFile(file, damaged, 0600); err != nil {
			t.Fatal(err)
		}
		b := diskEngine(t, dir, o)
		c := diskRequest(t, b, r, 0)
		if c.DiskWriteBytes == 0 || !slices.Equal(want, b.promptLogits) {
			t.Fatal("bad fallback", pos, c)
		}
		b.Close()
	}
}

func TestSessionDiskBudget(t *testing.T) {
	dir := qFixture(t)
	for _, bad := range []Options{{SessionDiskBytes: -1}, {SessionCacheDir: t.TempDir()}} {
		if _, err := Open(dir, bad); err == nil {
			t.Fatal("invalid options accepted")
		}
	}
	o := Options{SessionDiskBytes: 4 << 20, SessionCacheDir: t.TempDir()}
	other := filepath.Join(o.SessionCacheDir, "user.bin")
	if err := os.WriteFile(other, []byte("keep"), 0600); err != nil {
		t.Fatal(err)
	}
	e := diskEngine(t, dir, o)
	r := Request{Prompt: "test this file", MaxTokens: 1}
	size := e.snapshotBytes(len(r.Prompt))
	e.disk.budget = size - 1
	if c := diskRequest(t, e, r, 0); c.DiskWriteBytes != 0 {
		t.Fatal(c)
	}
	e.disk.budget = 2 * size
	run := func(key string, n int) string {
		t.Helper()
		r.Cache.Key = key
		c := diskRequest(t, e, r, n)
		if n == 0 && c.DiskWriteBytes != size {
			t.Fatal(c)
		}
		file, _ := e.disk.file(key)
		return file
	}
	a := run("a", 0)
	b := run("b", 0)
	past := time.Now().Add(-time.Minute)
	if err := os.Chtimes(b, past, past); err != nil {
		t.Fatal(err)
	}
	run("a", len(r.Prompt))
	run("c", 0)
	if _, err := os.Stat(b); !os.IsNotExist(err) {
		t.Fatal("oldest entry survived", err)
	}
	if _, err := os.Stat(a); err != nil {
		t.Fatal(err)
	}
	past = time.Now().Add(-time.Hour)
	if err := os.Chtimes(a, past, past); err != nil {
		t.Fatal(err)
	}
	run("a", 0)
	r.Cache.Explicit = true
	if c := diskRequest(t, e, r, 0); c.CacheWriteTokens != 0 || c.DiskWriteBytes != 0 {
		t.Fatal(c)
	}
	if _, err := os.Stat(a); !os.IsNotExist(err) {
		t.Fatal("bypass retained key", err)
	}
	if data, err := os.ReadFile(other); err != nil || string(data) != "keep" {
		t.Fatal("unrelated file modified", err)
	}
}

func TestSessionDiskMedia(t *testing.T) {
	_, dir := visionFixture(t)
	o := Options{SessionDiskBytes: 4 << 20, SessionCacheDir: t.TempDir(), Checkpoints: 3, CheckpointInterval: 20}
	prompt := func(red uint8) Request {
		r := visionRequest(Part{Image: solid(color.RGBA{red, 0, 0, 255})}, Part{Text: "describe"})
		r.Cache = CacheControl{Key: "picture", Explicit: true, ThroughMessage: 1, ThroughPart: 1}
		return r
	}
	a := diskEngine(t, dir, o)
	first := diskRequest(t, a, prompt(30), 0)
	if len(a.points) != 1 || first.CacheWriteTokens >= first.InputTokens || first.CacheWriteTokens == 0 {
		t.Fatal(first)
	}
	a.Close()
	b := diskEngine(t, dir, o)
	diskRequest(t, b, prompt(30), first.CacheWriteTokens)
	b.Close()
	diskRequest(t, diskEngine(t, dir, o), prompt(50), 0)
}

func TestSessionDiskCancellation(t *testing.T) {
	dir := qFixture(t)
	o := Options{SessionDiskBytes: 4 << 20, SessionCacheDir: t.TempDir()}
	e := diskEngine(t, dir, o)
	r := Request{Prompt: "the quick brown fox", MaxTokens: 1}
	c := diskRequest(t, e, r, 0)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if e.persistDisk(ctx, time.Hour, false) != 0 {
		t.Fatal("canceled write")
	}
	e.resetPrefix()
	if n, err := e.restoreDisk(ctx, e.tok.Encode(r.Prompt)); err != context.Canceled || n != 0 || len(e.prefix) != 0 {
		t.Fatal(n, err)
	}
	diskRequest(t, e, r, c.InputTokens)
}

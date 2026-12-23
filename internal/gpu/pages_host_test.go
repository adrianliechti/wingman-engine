//go:build cgo && (darwin || (linux && kerneltest))

package gpu

import (
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/kvpages"
)

func TestGPUPagedKVRetention(t *testing.T) {
	page := kvpages.PageSize
	m := new(pageMapping)
	if err := m.reserve(2*page, page); err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	// Simulate a successful view shrink followed by a rejected madvise.
	// The device can only address one page, but the session retains two.
	m.Resize(2 * page)
	b := &Executor{
		session: &session{kvRows: page / 4, history: []historyBuffer{
			{pages: m, deviceBuffer: deviceBuffer{bytes: page}},
			{deviceBuffer: deviceBuffer{bytes: 128}},
		}},
		kv:       []kvStorage{{slot: 0, rowBytes: 4}},
		bindings: []historyBinding{{page: page}},
		kvLimit:  2 * page / 4, pageSize: page,
	}
	if got, want := b.Session().Bytes(), int64(2*page+128); got != want {
		t.Fatalf("session charged %d bytes, want %d with unreclaimed suffix", got, want)
	}
	b.TrimKV(1)
	if got, want := b.Session().Bytes(), int64(page+128); got != want || b.kvRows != page/4 {
		t.Fatalf("retry charged %d bytes, want %d with unchanged view", got, want)
	}
}

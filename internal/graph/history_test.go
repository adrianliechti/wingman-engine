package graph

import (
	"bytes"
	"context"
	"errors"
	"io"
	"testing"
)

func TestHistoryLayout(t *testing.T) {
	p := &Program{}
	p.Op("conv", p.Alloc(20), nil, nil, nil, 1, 2, 3, 0)
	p.Op("rope4", p.Alloc(16), nil, nil, nil, 1, 2, 2, 4)
	p.Op("pack_kv", p.Alloc(5*7), nil, nil, nil, 1, 32, 32, 0).KVBits = 4
	p.Steps[2].Slots = 7
	p.Op("tap", p.Alloc(32*4), nil, nil, nil, 1, 4, 4, 0)
	p.Op("project", p.Alloc(99), nil, nil, nil, 99, 4, 0, 0)
	h := p.HistoryLayout(32)
	for _, tc := range []struct{ n, mutable, linear int }{
		{0, 0, 0}, {3, 6 + 15, 12}, {4, 8 + 20, 16 + 2}, {27, 18 + 35, 108 + 12},
	} {
		if h.Bytes(tc.n, false) != int64(tc.mutable*4) || h.Bytes(tc.n, true) != int64((tc.mutable+tc.linear)*4) {
			t.Errorf("at %d got %d partial, %d full", tc.n, h.Bytes(tc.n, false), h.Bytes(tc.n, true))
		}
	}
	move := func(HistoryRegion, int, []byte, bool) error { return nil }
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := h.Transfer(ctx, 3, true, bytes.NewReader([]byte{0}), nil, move); !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatal(err)
	}
	cancel()
	if err := h.Transfer(ctx, 3, true, nil, io.Discard, move); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

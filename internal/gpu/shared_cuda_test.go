//go:build linux && cgo && cuda && !kerneltest

package gpu

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

// Exercise independent mapping lifetimes and edits in both directions. A
// synthetic snapshot puts the branch inside page three even for packed KV.
func TestGPUSharedPrefixPages(t *testing.T) {
	if os.Getenv("WINGMAN_TEST_GPU") != "cuda" {
		t.Skip("run task test-gpu")
	}
	cfg, q, snap := qwenFixture(t, testmodel.Wide)
	cfg.PromptBatch = 8
	const limit = 131072
	ctx := context.Background()
	for _, bits := range []int{32, 8, 4} {
		t.Run(fmt.Sprint(bits), func(t *testing.T) {
			p, err := q.Plan(cfg, snap, limit)
			if err != nil {
				t.Fatal(err)
			}
			if err := p.PackKV(bits); err != nil {
				t.Fatal(err)
			}
			r, err := New(p, Options{Backend: Backend, Context: limit, KVBits: bits, PagedKV: true})
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			b := r.(*Executor)
			v := b.kv[0]
			rows := 2*b.pageSize/v.rowBytes + 7
			if rows >= limit {
				t.Skip("device granularity exceeds fixture context")
			}
			ids := make([]int, rows)
			data := bytes.Repeat([]byte{41}, int(b.HistoryBytes(rows, true)))
			if err := b.LoadHistory(ctx, bytes.NewReader(data), ids, true); err != nil {
				t.Fatal(err)
			}
			if err := b.Checkpoint(true); err != nil {
				t.Fatal(err)
			}
			source := b.Session()
			t.Run("grouped", func(t *testing.T) { checkGroupedPageEdits(t, b, ids, data) })
			branch, err := b.NewSession()
			if err != nil {
				t.Fatal(err)
			}
			defer source.Close()
			defer branch.Close()
			b.BindSession(branch)
			n, err := b.CopyPrefix(ctx, graph.PrefixSource{Session: source, Tokens: ids})
			if err != nil || n != int64(4*b.pageSize) {
				t.Fatalf("shared %d bytes, want two pages per matrix, %v", n, err)
			}
			var copied bytes.Buffer
			if err := b.SaveHistory(ctx, &copied, rows, true); err != nil || !bytes.Equal(copied.Bytes(), data) {
				t.Fatalf("bad fork: %v", err)
			}
			edit := (b.pageSize / v.rowBytes) + 3
			word := edit * v.rowBytes / 4
			move := func(offset int, value byte, write bool) {
				t.Helper()
				out := bytes.Repeat([]byte{value}, 4)
				region := graph.HistoryRegion{Slot: v.slot}
				if err := b.moveHistory(region, offset, out, write); err != nil || !bytes.Equal(out, bytes.Repeat([]byte{value}, 4)) {
					t.Fatalf("offset %d got %v, want %d, %v", offset, out, value, err)
				}
			}
			// Editing the original must preserve the rest of its partially
			// shared page and leave the child's second page untouched.
			b.BindSession(source)
			if err := b.PrepareKV(edit); err != nil {
				t.Fatal(err)
			}
			if b.history[v.slot].shared != b.pageSize {
				t.Fatal("wrong prefix after rewind")
			}
			move(word-1, 41, false)
			move(word, 7, true)
			b.BindSession(branch)
			move(word, 41, false)
			if err := b.Checkpoint(true); err != nil {
				t.Fatal(err)
			}
			child, err := b.NewSession()
			if err != nil {
				t.Fatal(err)
			}
			b.BindSession(child)
			if total, err := b.CopyPrefix(ctx, graph.PrefixSource{Session: branch, Tokens: ids}); err != nil || total != n {
				t.Fatal(total, err)
			}
			b.BindSession(branch)
			if err := b.PrepareKV(1); err != nil {
				t.Fatal(err)
			}
			move(v.rowBytes/4, 11, true)
			b.BindSession(source)
			move(v.rowBytes/4, 41, false)
			// Eviction drops only the donor's references.
			b.BindSession(child)
			source.Close()
			branch.Close()
			move(0, 41, false)
			move(v.rowBytes/4, 41, false)
			move(word, 41, false)
		})
	}
}

// Keep the initial session as an untouched sibling. Fork a donor and its
// child, then warm the two-row plan by appending to their private tails.
func checkGroupedPageEdits(t *testing.T, b *Executor, ids []int, data []byte) {
	ctx := context.Background()
	sibling := b.Session()
	defer b.BindSession(sibling)
	rows := make([]graph.DecodeRow, 2)
	for i := range rows {
		src := b.Session()
		fork, err := b.NewSession()
		if err != nil {
			t.Fatal(err)
		}
		defer fork.Close()
		b.BindSession(fork)
		n, err := b.CopyPrefix(ctx, graph.PrefixSource{Session: src, Tokens: ids})
		if err != nil || n != int64(4*b.pageSize) {
			t.Fatalf("fork %d shared %d bytes, want two pages per matrix, %v", i, n, err)
		}
		if err := b.Checkpoint(true); err != nil {
			t.Fatal(err)
		}
		rows[i] = graph.DecodeRow{Session: fork, Pos: len(ids), Token: 13 + i, Logits: make([]float32, len(b.logits))}
	}
	batch := func() {
		t.Helper()
		b.BindSession(sibling)
		if ok, err := b.ForwardBatch(ctx, rows); !ok || err != nil || b.Session() != sibling {
			t.Fatalf("grouped decode handled=%t, bound sibling=%t, err=%v", ok, b.Session() == sibling, err)
		}
	}
	batch()
	plan := &b.group.plans[2].ops[0]

	// The uniform snapshot also represents any shorter prefix. Restore only
	// mutable state so the two KV pages stay aliased until ForwardBatch.
	checkPages := func(row graph.DecodeRow, pages int) {
		t.Helper()
		for _, v := range b.kv {
			if got := row.Session.(*session).history[v.slot].shared; got != pages*b.pageSize {
				t.Fatalf("position %d slot %d shares %d bytes, want %d pages", row.Pos, v.slot, got, pages)
			}
		}
	}
	stride := b.kv[0].rowBytes
	for i, pos := range []int{b.pageSize/stride + 3, b.pageSize / (2 * stride)} {
		rows[i].Pos, rows[i].Token = pos, 51+i
		b.BindSession(rows[i].Session)
		if err := b.LoadHistory(ctx, bytes.NewReader(data), ids[:pos], false); err != nil {
			t.Fatal(err)
		}
		checkPages(rows[i], 2)
	}
	batch()
	if &b.group.plans[2].ops[0] != plan {
		t.Fatal("recreated the two-row plan")
	}
	history := func(s graph.Session, n int) []byte {
		t.Helper()
		b.BindSession(s)
		var out bytes.Buffer
		if err := b.SaveHistory(ctx, &out, n, true); err != nil {
			t.Fatal(err)
		}
		return out.Bytes()
	}
	if !bytes.Equal(history(sibling, len(ids)), data) {
		t.Fatal("grouped edits changed the untouched sibling")
	}
	serial, err := b.NewSession()
	if err != nil {
		t.Fatal(err)
	}
	defer serial.Close()
	for i, row := range rows {
		b.BindSession(serial)
		if err := b.LoadHistory(ctx, bytes.NewReader(data), ids[:row.Pos], true); err != nil {
			t.Fatal(err)
		}
		want, err := b.Forward(ctx, []int{row.Token}, row.Pos)
		if err != nil || !slices.Equal(row.Logits, want) {
			t.Fatalf("row %d at %d differs from serial logits, %v", i, row.Pos, err)
		}
		checkPages(row, row.Pos*stride/b.pageSize)
		if !bytes.Equal(history(serial, row.Pos+1), history(row.Session, row.Pos+1)) {
			t.Fatalf("row %d at %d differs from serial history", i, row.Pos)
		}
	}
}

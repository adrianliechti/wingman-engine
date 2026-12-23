//go:build cgo && (darwin || (linux && cuda) || kerneltest)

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

// Cross physical page boundaries in both directions, including packed KV
// and the predictor. The fixture has a small vocabulary and real weights.
func TestGPUPagedKV(t *testing.T) {
	if Backend != "scalar-test" && os.Getenv("WINGMAN_TEST_GPU") != Backend {
		t.Skip("run task test-gpu")
	}
	cfg, q, snap := qwenFixture(t, testmodel.MTP)
	const limit = 32768
	ctx := context.Background()
	for _, bits := range []int{32, 8, 4} {
		t.Run(fmt.Sprint(bits), func(t *testing.T) {
			p, err := q.PlanMTP(cfg, snap, limit)
			if err != nil {
				t.Fatal(err)
			}
			if err := p.PackKV(bits); err != nil {
				t.Fatal(err)
			}
			opt := Options{Backend: Backend, WeightOptions: graph.WeightOptions{Bits: 4}, Context: limit, KVBits: bits, MTP: true, PagedKV: true}
			r, err := New(p, opt)
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			b := r.(*Executor)
			initial := b.Session().Bytes()
			first := b.kvRows
			if len(b.kv) == 0 || first <= 0 || first >= limit {
				t.Fatalf("initial rows %d, buffers %d", first, len(b.kv))
			}
			run := func(ids []int, pos int) []float32 {
				t.Helper()
				out, err := r.Forward(ctx, ids, pos)
				if err != nil {
					t.Fatal(err)
				}
				return slices.Clone(out)
			}
			base := []int{2, 3, 5, 7, 11, 13, 17, 19, 23}
			tail := []int{29, 31, 37, 41}
			run(base, 0)
			var snapshot bytes.Buffer
			if err := r.SaveHistory(ctx, &snapshot, len(base), true); err != nil {
				t.Fatal(err)
			}
			want := run(tail, len(base))
			run(base, 0)
			if err := b.growKV(ctx, limit); err != nil {
				t.Fatal(err)
			}
			grown := b.Session().Bytes()
			if grown <= initial || b.kvRows != limit {
				t.Fatal("history did not grow")
			}
			t.Logf("context %d, initial rows %d, initial bytes %d, full bytes %d", limit, first, initial, grown)
			for _, v := range b.kv {
				region := graph.HistoryRegion{Slot: v.slot}
				pos := (limit*v.rowBytes)/4 - 1
				data := []byte{4, 3, 2, 1}
				if err := b.moveHistory(region, pos, data, true); err != nil {
					t.Fatal(err)
				}
				got := make([]byte, len(data))
				if err := b.moveHistory(region, pos, got, false); err != nil || !bytes.Equal(got, data) {
					t.Fatal("unmapped last page", got, err)
				}
			}
			firstSession := b.Session()
			other, err := b.NewSession()
			if err != nil {
				t.Fatal(err)
			}
			if other.Bytes() != initial {
				other.Close()
				t.Fatal("a cold session inherited extra pages")
			}
			b.BindSession(other)
			run(tail, 0)
			b.BindSession(firstSession)
			other.Close()
			b.TrimKV(len(base))
			if b.Session().Bytes() != initial || b.kvRows != first {
				t.Fatal("suffix pages retained")
			}
			var after bytes.Buffer
			if err := r.SaveHistory(ctx, &after, len(base), true); err != nil || !bytes.Equal(after.Bytes(), snapshot.Bytes()) {
				t.Fatal("growth changed live history", err)
			}
			if err := b.growKV(ctx, first+1); err != nil {
				t.Fatal(err)
			}
			if got := run(tail, len(base)); !slices.Equal(want, got) {
				t.Fatal("regrowth changed continuation logits")
			}
			if err := b.growKV(ctx, limit+1); err == nil {
				t.Fatal("accepted position beyond limit")
			}
			b.TrimKV(0)
			if err := r.LoadHistory(ctx, &snapshot, base, true); err != nil {
				t.Fatal(err)
			}
			if got := run(tail, len(base)); !slices.Equal(want, got) {
				t.Fatal("snapshot restore changed continuation logits")
			}
		})
	}
}

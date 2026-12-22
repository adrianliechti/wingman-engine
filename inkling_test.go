package engine

import (
	"context"
	"math"
	"slices"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

func inklingFixture(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	if err := testmodel.Inkling(dir); err != nil {
		t.Fatal(err)
	}
	return dir
}

func TestInkling(t *testing.T) {
	dir := inklingFixture(t)
	report, err := Inspect(dir)
	if err != nil || !report.Supported || report.KVBytesPerToken != 16*2*32*4 {
		t.Fatal(report, err)
	}
	e, err := Open(dir, Options{Context: 96, Bits: 4})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	checkPrefix(t, e)
	ids, err := e.encode(Request{Messages: []Message{{Role: "system", Text: "a"}, {Role: "user", Text: "hello"}}})
	if err != nil || !slices.Equal(ids[:4], []int{258, 260, 97, 262}) || !slices.Equal(ids[len(ids)-4:], []int{256, 260, 266, 262}) {
		t.Fatal(ids, err)
	}
	a, err := e.run.Forward(context.Background(), ids, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(a) != 270 || sample(a, 0, nil) < 0 {
		t.Fatal("invalid unpadded logits")
	}
	ref := slices.Clone(a)
	if _, err = e.run.Forward(context.Background(), ids[:9], 0); err != nil {
		t.Fatal(err)
	}
	b, err := e.run.Forward(context.Background(), ids[9:], 9)
	if err != nil {
		t.Fatal(err)
	}
	for j, v := range b {
		if math.Abs(float64(v-ref[j])) > 1e-6 {
			t.Fatalf("different logit %d, %g != %g", j, v, ref[j])
		}
	}
}

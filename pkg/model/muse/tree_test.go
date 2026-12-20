package muse

import (
	"math"
	"slices"
	"testing"
)

func lattice(n int) []float32 {
	edges := make([]float32, n*EdgeWidth)
	for depth := 0; depth < n; depth++ {
		row := edges[depth*EdgeWidth:]
		for j := 0; j < Candidates; j++ {
			row[Candidates*Candidates+j] = float32(depth*Candidates + j)
		}
	}
	return edges
}

func TestDraftTree(t *testing.T) {
	edges := lattice(5)
	// The first branch has 60% probability but none of its successors
	// is likely. The second branch has a single very likely successor.
	first := edges[EdgeWidth : EdgeWidth+Candidates]
	for i := range first {
		first[i] = -500
	}
	first[0], first[1] = float32(math.Log(.6)), float32(math.Log(.4))
	edges[2*EdgeWidth+Candidates+7] = 50
	edges[3*EdgeWidth+7*Candidates+5] = 50
	ids, parents, err := DraftTree(edges, 1, 256)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids, []int{1, 16, 17, 39, 53}) || !slices.Equal(parents, []uint8{0, 0, 0, 2, 3}) {
		t.Fatalf("tokens %v parents %v", ids, parents)
	}
}

func TestDraftTreeDepthAndTies(t *testing.T) {
	edges := lattice(16)
	for _, chain := range []bool{false, true} {
		if chain {
			for i := 1; i < 16; i++ {
				edges[i*EdgeWidth] = 1000
			}
		}
		ids, parents, err := DraftTree(edges, 9, 256)
		if err != nil {
			t.Fatal(err)
		}
		for i := 1; i < len(ids); i++ {
			id, parent := 16+i-1, 0
			if chain {
				id, parent = i*16, i-1
			}
			if ids[i] != id || int(parents[i]) != parent {
				t.Fatalf("chain=%v row %d got %d parent %d", chain, i, ids[i], parents[i])
			}
		}
	}
}

func TestDraftTreeRejectsInvalidLattice(t *testing.T) {
	for _, edges := range [][]float32{nil, lattice(1), lattice(17), lattice(3)[1:]} {
		if _, _, err := DraftTree(edges, 1, 256); err == nil {
			t.Fatalf("accepted %d elements", len(edges))
		}
	}
	for _, x := range []float32{-1, .5, 256, float32(math.NaN()), float32(math.Inf(1))} {
		edges := lattice(2)
		edges[EdgeWidth+Candidates*Candidates] = x
		if _, _, err := DraftTree(edges, 1, 256); err == nil {
			t.Fatalf("accepted token %g", x)
		}
	}
	for _, x := range []float32{float32(math.NaN()), float32(math.Inf(1))} {
		edges := lattice(2)
		edges[EdgeWidth+1] = x
		if _, _, err := DraftTree(edges, 1, 256); err == nil {
			t.Fatalf("accepted score %g", x)
		}
	}
}

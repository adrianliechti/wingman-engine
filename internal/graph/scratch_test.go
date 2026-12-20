package graph

import "testing"

func TestScratchLifetimes(t *testing.T) {
	var p Program
	small, large, live := p.Alloc(8), p.Alloc(16), p.Alloc(4)
	p.Steps = make([]Step, 24)
	p.Steps[0] = Step{Kind: "project", Dst: small}
	p.Steps[1] = Step{Kind: "rms", Dst: small, X: small}
	p.Steps[2] = Step{Kind: "project", Dst: live, X: small}
	p.Steps[6] = Step{Kind: "project", Dst: large}
	p.Steps[10] = Step{Kind: "silu", Dst: large, X: large}
	p.Steps[14] = Step{Kind: "project", Dst: small}
	p.Steps[20] = Step{Kind: "add", Dst: live, X: live, Y: small}
	sizes := map[*Buffer]int{small: 8, large: 16, live: 4}
	s := p.ScratchSlots(sizes)
	if s[small] != large || s[large] != large || s[live] != live {
		t.Fatal("unexpected assignment of reused buffer")
	}
	// The in-place activation reads the earlier contents of large.
	// A value live between them may not overwrite those contents.
	p.Steps[8] = Step{Kind: "project", Dst: small}
	if s = p.ScratchSlots(sizes); s[large] == s[small] {
		t.Fatal("reused an in-place input")
	}
	p.Steps[8] = Step{}
	// Four successive ops may be fused and read inputs from the first.
	p.Steps[3] = Step{Kind: "unknown", W: small}
	if s = p.ScratchSlots(sizes); s[large] == s[small] {
		t.Fatal("reused a buffer in a fused dispatch")
	}
}

func TestScratchExclusions(t *testing.T) {
	var p Program
	p.Lexical = p.Alloc(8)
	external, state, partial, draft := p.Alloc(4), p.Alloc(8), p.Alloc(16), p.Alloc(32)
	p.Steps = []Step{
		{Kind: "project", Dst: state, X: external},
		{Kind: "inject", Dst: state},
		{Kind: "tap", Dst: partial},
		{Kind: "project", Dst: draft, X: p.Lexical},
		{Kind: "project", Dst: external},
	}
	p.Draft = &Draft{Steps: []Step{{Kind: "project", X: draft}}}
	s := p.ScratchSlots(map[*Buffer]int{external: 4, state: 8, partial: 16, draft: 32, p.Lexical: 8})
	if len(s) > 0 {
		t.Fatal("assigned non-temporary data to a scratch slot")
	}
}

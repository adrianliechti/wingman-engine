package graph

import "testing"

func TestRecurrentViews(t *testing.T) {
	var p Program
	in, out := p.Alloc(64), p.Alloc(64)
	conv := func() *Buffer {
		y := p.Alloc(4 * 64)
		p.Op("conv", y, in, nil, nil, 32, 64, 1, 0)
		return y
	}
	a, b := conv(), conv()
	p.Op("l2", a, a, nil, nil, 1, 64, 0, 0)
	p.Op("m_qkv", out, nil, b, a, 1, 0, 64, 64)
	c := conv()
	p.Op("add", out, c, in, nil, 1, 64, 0, 0)
	d := p.Alloc(64 * 129)
	p.Op("delta", d, in, nil, nil, 64, 128, 0, 0)
	e := p.Alloc(32 * 2)
	p.Op("pool", e, in, nil, nil, 1, 32, 0, 0)

	const batch = 37
	views := p.RecurrentViews(batch)
	block := views[b].Storage
	if block == nil || views[a].Storage == block || views[e].Storage == block {
		t.Fatal("overlapping outputs or different pitches share rows")
	}
	if views[c].Storage != block || views[d].Storage != block || views[out].Storage != nil {
		t.Fatal("expected disjoint recurrent outputs to reuse the same rows")
	}
	const rows = batch * 64
	if views[b].Offset != rows || views[c].Offset != rows+3*64 || views[d].Offset != rows+6*64 ||
		block.Rows != rows || block.History != 64*(6+128) {
		t.Fatalf("invalid layout: %+v %+v", *block, views)
	}
}

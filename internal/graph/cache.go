package graph

import "fmt"

// SlidingKV includes both target and assistant rings. Use the attention
// readers so packed KV and the different key/value producers are handled
// alike. Linear history remains in place when a prompt is restored.
func (p *Program) SlidingKV() []*Buffer {
	var buffers []*Buffer
	seen := make(map[*Buffer]bool)
	collect := func(ops []Step) {
		for _, op := range ops {
			if op.Slots > 0 && (op.Kind == "score" || op.Kind == "mix") && !seen[op.Y] {
				buffers = append(buffers, op.Y)
				seen[op.Y] = true
			}
		}
	}
	collect(p.Steps)
	if p.Draft != nil {
		collect(p.Draft.Steps)
	}
	return buffers
}

// PackKV inserts a group quantizer after the existing K and V producers.
// Compute in the regular activation precision, and keep the indexer and
// recurrent state unchanged. A group of 32 uses one scale and 4 or 8 words.
func (p *Program) PackKV(bits int) error {
	if bits == 0 || bits == 32 {
		return nil
	}
	if bits != 4 && bits != 8 {
		return fmt.Errorf("kv bits must be 4, 8 or 32")
	}
	targets := map[*Buffer]bool{}
	for _, op := range p.Steps {
		if op.Kind == "score" || op.Kind == "mix" {
			targets[op.Y] = true
		}
	}
	scratch := map[int]*Buffer{}
	steps := p.Steps
	p.Steps = nil
	for _, op := range steps {
		if op.Kind == "score" || op.Kind == "mix" {
			op.KVBits = bits
		}
		if !targets[op.Dst] {
			p.Steps = append(p.Steps, op)
			continue
		}
		width := op.Stride
		if width == 0 || width%32 != 0 {
			return fmt.Errorf("kv packing requires whole groups of 32 channels")
		}
		if scratch[width] == nil {
			scratch[width] = p.Alloc(width)
		}
		dst := op.Dst
		dst.N = dst.N / 32 * (bits + 1)
		op.Dst = scratch[width]
		slots := op.Slots
		op.Stride, op.Slots = 0, 0
		p.Steps = append(p.Steps, op)
		pack := p.Op("pack_kv", dst, op.Dst, nil, nil, width/32, 32, width, 0)
		pack.KVBits, pack.Slots = bits, slots
		p.Output++
	}
	return nil
}

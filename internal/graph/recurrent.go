package graph

// RecurrentStorage holds reusable prompt rows followed by all histories
// that share them. Sizes and offsets count float32 elements.
type RecurrentStorage struct {
	Rows, History int
}

type RecurrentView struct {
	Storage *RecurrentStorage
	Offset  int
}

// RecurrentViews lets successive layers reuse the same batch of output
// rows. A layer's history must survive every later layer, including when
// replaying a partial prompt. Keep those histories in disjoint ranges.
func (p *Program) RecurrentViews(batch int) map[*Buffer]RecurrentView {
	last := make(map[*Buffer]int)
	for i, op := range p.Steps {
		last[op.Dst], last[op.X], last[op.Y], last[op.W] = i, i, i, i
	}
	type block struct {
		storage *RecurrentStorage
		until   int
	}
	byPitch := make(map[int]block)
	views := make(map[*Buffer]RecurrentView)
	for i, op := range p.Steps {
		pitch, n := op.State()
		if n == 0 || views[op.Dst].Storage != nil {
			continue
		}
		b := byPitch[pitch]
		if b.storage == nil || b.until >= i {
			b.storage = &RecurrentStorage{Rows: batch * pitch}
		}
		views[op.Dst] = RecurrentView{b.storage, b.storage.Rows + b.storage.History}
		b.storage.History += n
		b.until = last[op.Dst]
		byPitch[pitch] = b
	}
	return views
}

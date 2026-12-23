package cpu

import "github.com/adrianliechti/wingman-engine/internal/graph"

type session struct {
	history   map[*graph.Buffer][]float32
	snapshots map[*graph.Buffer][]float32
	table     graph.TableSession
	mediaRows map[int][]float32
	positions [][3]uint32
}

func newSession(p *graph.Program) *session {
	s := &session{history: make(map[*graph.Buffer][]float32)}
	if p.Table != nil {
		s.table = p.Table.NewSession()
	}
	return s
}

func (s *session) Bytes() int64 {
	var n int64
	for _, data := range s.history {
		n += int64(cap(data)) * 4
	}
	for _, data := range s.snapshots {
		n += int64(cap(data)) * 4
	}
	return n
}

func (s *session) Close() { *s = session{} }

func (b *Executor) Session() graph.Session { return b.session }

func (b *Executor) NewSession() (graph.Session, error) {
	s := newSession(b.p)
	for v := range b.history {
		s.history[v] = make([]float32, v.N)
	}
	return s, nil
}

func (b *Executor) BindSession(next graph.Session) {
	b.session = next.(*session)
	for v, data := range b.history {
		b.values[v] = data
	}
}

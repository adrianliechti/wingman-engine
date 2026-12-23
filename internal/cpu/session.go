package cpu

import "github.com/adrianliechti/wingman-engine/internal/graph"

type session struct {
	history   map[*graph.Buffer][]float32
	snapshots map[*graph.Buffer][]float32
	table     graph.TableSession
	mediaRows map[int][]float32
	positions [][3]uint32
	pages     []pageMapping
	pageRows  int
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
	for v, data := range s.history {
		if len(s.pages) == 0 || !pageEligible(v) {
			n += int64(cap(data)) * 4
		}
	}
	for _, m := range s.pages {
		n += int64(m.Used)
	}
	for _, data := range s.snapshots {
		n += int64(cap(data)) * 4
	}
	return n
}

func (s *session) Close() {
	for i := range s.pages {
		s.pages[i].Close()
	}
	*s = session{}
}

func (b *Executor) Session() graph.Session { return b.session }

func (b *Executor) NewSession() (graph.Session, error) {
	s := newSession(b.p)
	for v := range b.history {
		if len(b.pages) > 0 && pageEligible(v) {
			if err := s.reserve(v); err != nil {
				s.Close()
				return nil, err
			}
		} else {
			s.history[v] = make([]float32, v.N)
		}
	}
	return s, nil
}

func (b *Executor) BindSession(next graph.Session) {
	b.session = next.(*session)
	for v, data := range b.history {
		b.values[v] = data
	}
}

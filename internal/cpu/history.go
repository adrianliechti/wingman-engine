package cpu

import (
	"context"
	"encoding/binary"
	"io"
	"math"

	"github.com/adrianliechti/wingman-engine/internal/graph"
)

func (b *Executor) HistoryBytes(tokens int, full bool) int64 {
	return b.layout.Bytes(tokens, full)
}

func (b *Executor) moveHistory(r graph.HistoryRegion, offset int, data []byte, restore bool) error {
	values := b.values[r.Buffer][offset:][:len(data)/4]
	if restore {
		for i := range values {
			values[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
		}
	} else {
		for i, v := range values {
			binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(v))
		}
	}
	return nil
}

func (b *Executor) SaveHistory(ctx context.Context, dst io.Writer, tokens int, full bool) error {
	return b.layout.Transfer(ctx, tokens, full, nil, dst, b.moveHistory)
}

func (b *Executor) LoadHistory(ctx context.Context, src io.Reader, ids []int, full bool) error {
	b.growKV(len(ids))
	if err := b.layout.Transfer(ctx, len(ids), full, src, nil, b.moveHistory); err != nil {
		return err
	}
	if b.table != nil {
		b.table.Resume(ids)
	}
	return nil
}

func (b *Executor) CopyPrefix(ctx context.Context, p graph.PrefixSource) (int64, error) {
	from := p.Session.(*session)
	b.growKV(len(p.Tokens))
	err := b.layout.CopyPrefix(ctx, p, func(r graph.HistoryRegion, offset, words int, saved bool) error {
		src, first := from.history[r.Buffer], offset
		if saved {
			src, first = from.snapshots[r.Buffer], offset-r.Offset
		}
		if len(src) < first+words {
			return io.ErrUnexpectedEOF
		}
		copy(b.history[r.Buffer][offset:], src[first:first+words])
		return nil
	})
	if err == nil && b.table != nil {
		b.table.Resume(p.Tokens)
	}
	return 0, err
}

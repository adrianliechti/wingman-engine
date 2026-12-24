package qwen

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"slices"
	"sort"
	"sync"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
)

// Each Qwen4 token needs only 16 rows from the BF16, FP8 or INT4 lexical table.
// Keep open file handles to the original shards and fetch just those rows.
type ngramTable struct {
	shards                      []checkpoint.Tensor
	starts                      []int64
	metadata                    [3]checkpoint.Tensor
	scale                       checkpoint.Tensor
	fp8                         [256]float32
	files                       map[string]*os.File
	multipliers, offsets, sizes []int64
	eos                         int
	width, rowBytes             int
	int4                        bool
	scratch                     []byte
	requests                    []ngramRead
	readErrors                  [128]error
}

// Fetch finishes its reads before switching sessions, so only token
// history is private. File handles and read scratch stay with the table.
type ngramSession struct {
	*ngramTable
	history, saved [2]int
	previous       [MaxDraftTokens][2]int
}

func (n *ngramTable) NewSession() graph.TableSession {
	return &ngramSession{ngramTable: n}
}

func (q *Config) ngramLayout(s *checkpoint.Snapshot, prefix string, c graph.Config) (*ngramTable, error) {
	h := q.NHeads * 2
	width := c.Hidden / h
	n := &ngramTable{eos: c.EOS, width: width, rowBytes: width * 2}
	dtype := "BF16"
	if q.NVFP4 || s.Package != nil && s.Package.Table == "fp8" {
		n.rowBytes, dtype = width, "F8_E4M3"
		n.scale = s.Tensors[prefix+"ngram_embedding.weight_scale"]
		if n.scale.DType != "F32" || !slices.Equal(n.scale.Shape, []int{1}) {
			return nil, fmt.Errorf("expected Qwen4 FP8 n-gram scale")
		}
	} else if s.Package != nil && s.Package.Table == "int4" {
		n.int4, dtype = true, "U8"
		n.rowBytes = checkpoint.TableRowBytes4(width)
		if n.rowBytes == 0 {
			return nil, fmt.Errorf("invalid Qwen4 INT4 n-gram width %d", width)
		}
	}
	for i, name := range []string{"layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"} {
		t := s.Tensors[prefix+name]
		want := h
		if i == 0 {
			want = 3
		}
		if t.DType != "I64" || !slices.Equal(t.Shape, []int{want}) {
			return n, fmt.Errorf("invalid Qwen4 %s", name)
		}
		n.metadata[i] = t
	}
	var offset int64
	for i := range q.Parts {
		name := fmt.Sprintf("%sngram_embedding.shard_%d.weight", prefix, i)
		t := s.Tensors[name]
		if t.DType != dtype || t.StoredBits() != 0 || len(t.Shape) != 2 || t.Shape[0] < 1 || t.Size/int64(t.Shape[0]) != int64(n.rowBytes) || int64(t.Shape[0]) > math.MaxInt64-offset {
			return n, fmt.Errorf("invalid Qwen4 table %s", name)
		}
		n.shards = append(n.shards, t)
		n.starts = append(n.starts, offset)
		offset += int64(t.Shape[0])
	}
	n.starts = append(n.starts, offset)
	return n, nil
}
func (n *ngramTable) Open() error {
	n.files = map[string]*os.File{}
	if n.scale.Size != 0 {
		w, err := n.scale.Load(0, "")
		if err != nil {
			return err
		}
		scale := math.Float32frombits(binary.LittleEndian.Uint32(w.Data))
		w.Close()
		if !(scale > 0 && scale <= math.MaxFloat32/448) {
			return fmt.Errorf("invalid Qwen4 FP8 n-gram scale %g", scale)
		}
		for i := range n.fp8 {
			n.fp8[i] = checkpoint.E4M3(byte(i)) * scale
		}
	}
	for i, dst := range []*[]int64{&n.multipliers, &n.offsets, &n.sizes} {
		t := n.metadata[i]
		f, err := os.Open(t.File)
		if err != nil {
			return err
		}
		raw := make([]byte, t.Size)
		_, err = f.ReadAt(raw, t.Offset)
		f.Close()
		if err != nil {
			return err
		}
		if err := t.VerifyBytes(raw); err != nil {
			return err
		}
		*dst = make([]int64, t.Shape[0])
		for j := range *dst {
			(*dst)[j] = int64(binary.LittleEndian.Uint64(raw[8*j:]))
		}
	}
	total := n.starts[len(n.shards)]
	for i, base := range n.offsets {
		if base < 0 || base >= total || n.sizes[i] <= 0 || n.sizes[i] > total-base {
			return fmt.Errorf("invalid Qwen4 n-gram bounds at head %d", i)
		}
	}
	return nil
}
func (n *ngramTable) Close() {
	for _, f := range n.files {
		f.Close()
	}
}

type ngramRead struct {
	f      *os.File
	offset int64
}

// Plan in token order so n-gram history and the lazy file map are only
// accessed by the calling goroutine. Each read has a distinct output row.
func (n *ngramSession) plan(id, pos int) error {
	if pos == 0 {
		n.history = [2]int{n.eos, n.eos}
	}
	hash := int64(id)*n.multipliers[0] ^ int64(n.history[0])*n.multipliers[1]
	for i, size := range n.sizes {
		if i == len(n.sizes)/2 {
			hash ^= int64(n.history[1]) * n.multipliers[2]
		}
		index := hash % size
		if index < 0 {
			index += size
		}
		index += n.offsets[i]
		part := sort.Search(len(n.shards), func(j int) bool { return n.starts[j+1] > index })
		t := n.shards[part]
		f := n.files[t.File]
		if f == nil {
			var err error
			f, err = os.Open(t.File)
			if err != nil {
				return err
			}
			n.files[t.File] = f
		}
		off := t.Offset + (index-n.starts[part])*int64(n.rowBytes)
		n.requests = append(n.requests, ngramRead{f, off})
	}
	copy(n.previous[1:], n.previous[:])
	n.previous[0] = n.history
	n.history = [2]int{id, n.history[0]}
	if id == n.eos {
		n.history[1] = n.eos
	}
	return nil
}

func (n *ngramSession) Fetch(dst []float32, ids []int, pos int) error {
	n.requests = n.requests[:0]
	for i, id := range ids {
		if err := n.plan(id, pos+i); err != nil {
			return err
		}
	}
	// A long prompt can require tens of thousands of independent SSD reads.
	// Keep at least 16 rows per extra reader. Decode needs only eight readers.
	workers := min(len(n.readErrors), max(8, len(n.requests)/16))
	if len(n.requests) < 8 {
		workers = 1
	}
	if n.scratch == nil {
		n.scratch = make([]byte, len(n.readErrors)*n.rowBytes)
	}
	width := n.width
	read := func(k int) error {
		row := n.scratch[k*n.rowBytes:][:n.rowBytes]
		for i := k; i < len(n.requests); i += workers {
			r := n.requests[i]
			if _, err := r.f.ReadAt(row, r.offset); err != nil {
				return err
			}
			if n.int4 {
				w := checkpoint.Weight{Rows: 1, Cols: width, Bits: 4, Data: row}
				w.Row(dst[i*width:][:width], 0)
				continue
			}
			if n.scale.Size != 0 {
				for j, v := range row {
					if v&127 == 127 {
						return fmt.Errorf("non-finite Qwen4 FP8 embedding")
					}
					dst[i*width+j] = n.fp8[v]
				}
				continue
			}
			for j := range width {
				dst[i*width+j] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(row[2*j:])) << 16)
			}
		}
		return nil
	}
	if workers == 1 {
		return read(0)
	}
	var wg sync.WaitGroup
	wg.Add(workers - 1)
	for k := 1; k < workers; k++ {
		go func() { defer wg.Done(); n.readErrors[k] = read(k) }()
	}
	n.readErrors[0] = read(0)
	wg.Wait()
	for _, err := range n.readErrors[:workers] {
		if err != nil {
			return err
		}
	}
	return nil
}

func (n *ngramTable) Bytes() int64 {
	var total int64
	for _, t := range n.shards {
		total += t.Size
	}
	return total
}

func (n *ngramSession) Checkpoint(save bool) {
	if save {
		n.saved = n.history
	} else {
		n.history = n.saved
	}
}

// Resume rebuilds the last two lexical IDs without reading any embeddings.
func (n *ngramSession) Resume(ids []int) {
	n.history = [2]int{n.eos, n.eos}
	for _, id := range ids[max(0, len(ids)-2):] {
		n.history = [2]int{id, n.history[0]}
		if id == n.eos {
			n.history[1] = n.eos
		}
	}
}

// Rewind discards the rejected verification suffix without touching the
// prompt checkpoint, including when the suffix contains an EOS.
func (n *ngramSession) Rewind(count int) { n.history = n.previous[count-1] }

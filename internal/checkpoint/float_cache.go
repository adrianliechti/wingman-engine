package checkpoint

// Adapter stores the two projections of a low-rank weight update.
type Adapter struct {
	A, B Visual
	Rank int
}

type floatKey struct {
	file   string
	offset int64
}

// FloatCache expands source weights on demand. One serialized model shares
// the cache between host preprocessing and CPU projections.
type FloatCache struct {
	// MaxBytes limits expanded matrices. Zero selects the 2 GiB default.
	MaxBytes int64
	values   map[floatKey][]float32
	bytes    int64
	raw      []byte
	scratch  []float32
}

// Read returns a view that may be reused by the next large read.
func (c *FloatCache) Read(p Visual) ([]float32, error) {
	if p.Count == 0 {
		return nil, nil
	}
	t, ok := p.FloatTensor()
	key := floatKey{t.File, t.Offset}
	if ok {
		if x := c.values[key]; x != nil {
			return x, nil
		}
	}
	if cap(c.raw) < p.Bytes() {
		c.raw = make([]byte, p.Bytes())
	}
	raw := c.raw[:p.Bytes()]
	size := int64(p.Count) * 4
	limit := c.MaxBytes
	if limit == 0 {
		limit = 2 << 30
	}
	if ok && (p.Count <= 8192 || c.bytes+size <= limit) {
		x := make([]float32, p.Count)
		if err := p.Read(x, raw); err != nil {
			return nil, err
		}
		if c.values == nil {
			c.values = make(map[floatKey][]float32)
		}
		c.values[key] = x
		c.bytes += size
		return x, nil
	}
	if cap(c.scratch) < p.Count {
		c.scratch = make([]float32, p.Count)
	}
	x := c.scratch[:p.Count]
	if err := p.Read(x, raw); err != nil {
		return nil, err
	}
	return x, nil
}

// ReleaseScratch drops temporary storage between requests and keeps cached weights.
func (c *FloatCache) ReleaseScratch() { c.raw, c.scratch = nil, nil }

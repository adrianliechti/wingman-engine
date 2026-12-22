package whisper

import (
	"fmt"

	"github.com/adrianliechti/wingman-engine/internal/audio"
	"github.com/adrianliechti/wingman-engine/internal/kernels/activation"
)

type run struct {
	*Model
	audio.Run
	cache [decLayers]layerCache
	pos   int
}

type layerCache struct {
	keys, values   []float32
	crossK, crossV []float32
}

func (r *run) encode(mel []float32) []float32 {
	x := r.Conv(mel, r.conv1, 3, 1, 1, sourceFrames*2)
	activation.GELU(x, false)
	x = r.Conv(x, r.conv2, 3, 1, 2, sourceFrames)
	activation.GELU(x, false)
	audio.Add(x, r.Read(r.encPos))
	for i := range r.encoder {
		if !r.OK() {
			return nil
		}
		b := &r.encoder[i]
		a := &b.self
		z := r.Norm(x, a.norm, 1e-5)
		q, k, v := r.Linear(z, a.q), r.Linear(z, a.k), r.Linear(z, a.v)
		r.Attend(q, k, v, heads, headWidth)
		audio.Add(x, r.Linear(q, a.out))
		audio.Add(x, r.GELU(r.Norm(x, b.norm, 1e-5), b.up, b.down))
	}
	return r.Norm(x, r.encNorm, 1e-5)
}

// Cache cross-attention projections for the entire 30 s window, and
// rebuild self-attention history from the prompt for each decode.
func (r *run) prepare(encoded []float32) {
	r.pos = 0
	for i := range r.decoder {
		c, a := &r.cache[i], &r.decoder[i].cross
		if c.keys == nil {
			c.keys = make([]float32, Context*hidden)
			c.values = make([]float32, Context*hidden)
		}
		c.crossK = r.Linear(encoded, a.k)
		c.crossV = r.Linear(encoded, a.v)
	}
}

func (r *run) step(ids ...int) []float32 {
	if !r.OK() {
		return nil
	}
	end := r.pos + len(ids)
	if len(ids) == 0 || end > Context {
		r.Err = fmt.Errorf("Whisper decoder position %d out of range", end)
		return nil
	}
	t, _ := r.tokens.W.FloatTensor()
	x, err := t.ReadRows(ids)
	if err != nil {
		r.Err = err
		return nil
	}
	pos := r.Read(r.decPos)
	if !r.OK() {
		return nil
	}
	audio.Add(x, pos[r.pos*hidden:end*hidden])
	for i := range r.decoder {
		c, b := &r.cache[i], &r.decoder[i]
		a := &b.self
		z := r.Norm(x, a.norm, 1e-5)
		q := r.Linear(z, a.q)
		copy(c.keys[r.pos*hidden:], r.Linear(z, a.k))
		copy(c.values[r.pos*hidden:], r.Linear(z, a.v))
		if !r.OK() {
			return nil
		}
		r.Err = r.Device.GroupedAttention(q, c.keys[:end*hidden], c.values[:end*hidden], heads, heads, headWidth, 0, 0.125, true)
		audio.Add(x, r.Linear(q, a.out))
		a = &b.cross
		q = r.Linear(r.Norm(x, a.norm, 1e-5), a.q)
		r.Attend(q, c.crossK, c.crossV, heads, headWidth)
		audio.Add(x, r.Linear(q, a.out))
		audio.Add(x, r.GELU(r.Norm(x, b.norm, 1e-5), b.up, b.down))
	}
	r.pos = end
	// The vocabulary head shares the decoder embedding matrix.
	return r.Linear(r.Norm(x[len(x)-hidden:], r.decNorm, 1e-5), r.tokens)
}

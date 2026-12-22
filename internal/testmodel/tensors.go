package testmodel

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
)

type tensorHeader struct {
	DType   string `json:"dtype"`
	Shape   []int  `json:"shape"`
	Offsets [2]int `json:"data_offsets"`
}

// A deterministic BF16 shard for floating point model fixtures.
type shard struct {
	fields map[string]tensorHeader
	body   []byte
	rng    *rand.Rand
}

func newShard(seed uint64) *shard {
	return &shard{fields: make(map[string]tensorHeader), rng: rand.New(rand.NewPCG(seed, 47))}
}

func (s *shard) add(name string, shape ...int) {
	count, offset := 1, len(s.body)
	for _, n := range shape {
		count *= n
	}
	scale := float32(.5 / math.Sqrt(float64(shape[len(shape)-1])))
	for range count {
		x := float32(s.rng.NormFloat64())
		value := x * scale
		if len(shape) == 1 {
			value = 1 + .05*x
		}
		s.body = binary.LittleEndian.AppendUint16(s.body, uint16(math.Float32bits(value)>>16))
	}
	s.fields[name] = tensorHeader{"BF16", shape, [2]int{offset, len(s.body)}}
}

func (s *shard) affine(name string, shape ...int) {
	s.add(name+".weight", shape...)
	s.add(name+".bias", shape[0])
}

func (s *shard) save(dir, file string) error {
	header, err := json.Marshal(s.fields)
	if err != nil {
		return err
	}
	for len(header)%8 != 0 {
		header = append(header, ' ')
	}
	data := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
	return os.WriteFile(filepath.Join(dir, file), append(append(data, header...), s.body...), 0600)
}

func writeJSON(dir string) func(string, any) error {
	return func(file string, v any) error {
		data, err := json.Marshal(v)
		if err != nil {
			return err
		}
		return os.WriteFile(filepath.Join(dir, file), data, 0600)
	}
}

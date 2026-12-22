package engine

import "testing"

func TestInvalidKVBits(t *testing.T) {
	if _, err := Open(qFixture(t), Options{KVBits: 3}); err == nil {
		t.Fatal("invalid KV precision accepted")
	}
}

func TestKVEstimates(t *testing.T) {
	dir := qFixture(t)
	r, err := Inspect(dir)
	if err != nil {
		t.Fatal(err)
	}
	for bits, expected := range map[int]int64{32: r.KVBytesAt4096, 8: r.KVBytesAt4096Int8, 4: r.KVBytesAt4096Int4} {
		model, err := Open(dir, Options{KVBits: bits, Context: r.ContextLimit})
		if err != nil {
			t.Fatal(err)
		}
		p := model.run.(*cpuRunner)
		var actual int64
		for _, op := range p.p.Steps {
			if op.Kind == "score" || op.Kind == "mix" || op.Kind == "index_score" {
				actual += int64(len(p.values[op.Y])) * 4
			}
		}
		model.Close()
		if expected != actual {
			t.Fatalf("KV bits=%d estimate %d, actual %d", bits, expected, actual)
		}
	}
}

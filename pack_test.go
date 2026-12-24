package engine

import (
	"context"
	"errors"
	"image/color"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

func packFixture(t *testing.T, src string, o PackOptions) (string, PackReport) {
	t.Helper()
	ctx := context.Background()
	out := filepath.Join(t.TempDir(), "standalone")
	o.DryRun = true
	plan, err := Pack(ctx, src, out, o)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(out); !os.IsNotExist(err) {
		t.Fatal("dry run created output")
	}
	o.DryRun = false
	var previous, total int64
	o.Progress = func(done, size int64) {
		if done < previous || done > size || total > 0 && total != size {
			t.Fatal(done, previous, size, total)
		}
		previous, total = done, size
	}
	report, err := Pack(ctx, src, out, o)
	if err != nil {
		t.Fatal(err)
	}
	if previous != total || total == 0 || report.OutputBytes != plan.OutputBytes || report.WeightBytes != plan.WeightBytes || len(report.ID) != 64 {
		t.Fatalf("plan %+v, got %+v, progress %d/%d", plan, report, previous, total)
	}
	files, err := os.ReadDir(out)
	if err != nil {
		t.Fatal(err)
	}
	var size int64
	for _, f := range files {
		st, err := f.Info()
		if err != nil || !st.Mode().IsRegular() || strings.HasSuffix(f.Name(), ".safetensors") {
			t.Fatal(f.Name(), err)
		}
		size += st.Size()
	}
	if size != report.OutputBytes {
		t.Fatalf("wrote %d, reported %d", size, report.OutputBytes)
	}
	return out, report
}

func TestPackStandalone(t *testing.T) {
	for _, tc := range []struct {
		name                string
		model               func(string) error
		bits, expert, group int
	}{
		{"source", testmodel.Random, 0, 0, 0},
		{"qwen", testmodel.Random, 4, 0, 0},
		{"source-dense", testmodel.Random, 0, 4, 64},
		{"vision", testmodel.Vision, 8, 4, 32},
		{"mtp", testmodel.MTP, 4, 4, 64},
		{"gemma", func(dir string) error { return testmodel.Gemma(dir, false, false) }, 8, 0, 0},
		{"gemma-moe", func(dir string) error { return testmodel.Gemma(dir, true, false) }, 4, 8, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			src, cache := t.TempDir(), t.TempDir()
			if err := tc.model(src); err != nil {
				t.Fatal(err)
			}
			// Cover the compatibility tokenizer layout as well.
			if tc.name == "qwen" {
				dst := filepath.Join(src, "tokenizer-compat")
				if err := os.Mkdir(dst, 0700); err != nil {
					t.Fatal(err)
				}
				if err := os.Rename(filepath.Join(src, "tokenizer.json"), filepath.Join(dst, "tokenizer.json")); err != nil {
					t.Fatal(err)
				}
			}
			probe := func(dir string, o Options) ([]float32, string, Chunk) {
				t.Helper()
				e, err := Open(dir, o)
				if err != nil {
					t.Fatal(err)
				}
				defer e.Close()
				ctx := context.Background()
				var logits []float32
				at := 0
				for _, ids := range [][]int{{10, 20, 30, 40, 55, 80, 21, 53}, {14}, {50}} {
					row, err := e.run.Forward(ctx, ids, at)
					if err != nil {
						t.Fatal(err)
					}
					logits = append(logits, row...)
					at += len(ids)
				}
				if e.cfg.Gemma != nil {
					// The fixture only assigns text to a subset of its vocabulary.
					return logits, "", Chunk{}
				}
				request := Request{Prompt: "Test packing", MaxTokens: 7}
				if tc.name == "vision" {
					request = visionRequest(Part{Image: solid(color.RGBA{R: 128, A: 255})}, Part{Text: "What color?"})
				}
				text, end, err := collect(e, request)
				if err != nil {
					t.Fatal(err)
				}
				logits = append(logits, e.promptLogits...)
				return logits, text, end
			}
			want, text, end := probe(src, Options{Bits: tc.bits, ExpertBits: tc.expert, ExpertGroupSize: tc.group, CacheDir: cache})
			out, r := packFixture(t, src, PackOptions{Bits: tc.bits, ExpertBits: tc.expert, ExpertGroupSize: tc.group, CacheDir: cache, Revision: "test-revision"})
			for _, dir := range []string{src, cache} {
				if err := os.RemoveAll(dir); err != nil {
					t.Fatal(err)
				}
			}
			moved := filepath.Join(t.TempDir(), "new location")
			if err := os.Rename(out, moved); err != nil {
				t.Fatal(err)
			}
			if !IsPackage(moved) {
				t.Fatal("package was not detected")
			}
			if err := VerifyPack(context.Background(), moved); err != nil {
				t.Fatal(err)
			}
			in, err := Inspect(moved)
			if err != nil || !in.Supported || in.Package == nil || in.Package.ID != r.ID || in.Package.Revision != "test-revision" || in.StoredWeightBytes != r.WeightBytes || in.WeightBytes4 != 0 || in.DiskEmbeddingBytes != r.DiskEmbeddingBytes {
				t.Fatal(in, r, err)
			}
			got, actual, finish := probe(moved, Options{CacheDir: cache})
			if !slices.Equal(got, want) || text != actual || end.Speculation != finish.Speculation || end.OutputTokens != finish.OutputTokens || end.Finish != finish.Finish {
				t.Fatalf("logits match %v, output %q/%q, end %+v/%+v", slices.Equal(got, want), text, actual, end, finish)
			}
			if _, err := os.Stat(cache); !os.IsNotExist(err) {
				t.Fatal("package opened the conversion cache")
			}
			conflict := 8
			if tc.bits == 8 {
				conflict = 4
			}
			if _, err := Open(moved, Options{Bits: conflict}); err == nil {
				t.Fatal("accepted conflicting weight precision")
			}
		})
	}
}

func TestPackBalancedTable(t *testing.T) {
	for _, table := range []string{"fp8", "int4"} {
		t.Run(table, func(t *testing.T) { checkBalancedTable(t, table) })
	}
}

func checkBalancedTable(t *testing.T, format string) {
	src := qFixture(t)
	out, r := packFixture(t, src, PackOptions{Bits: 4, Profile: "balanced", ExpertGroupSize: 64, Table: format, CacheDir: "-"})
	base, err := Inspect(src)
	wantSize, maxError := base.DiskEmbeddingBytes/2, .04
	if format == "int4" {
		wantSize, maxError = base.DiskEmbeddingBytes/32*10, .10
	}
	if err != nil || r.Table != format || r.DiskEmbeddingBytes != wantSize || r.WeightBytes <= base.WeightBytes4ExpertGroup64 || r.WeightBytes >= base.WeightBytes8Experts4 {
		t.Fatal(r, base, err)
	}
	inspected, err := Inspect(out)
	if err != nil || inspected.Package.Table != format || inspected.DiskEmbeddingBytes != wantSize {
		t.Fatal(inspected, err)
	}
	e, err := Open(out, Options{Bits: 4, ExpertBits: 4, ExpertGroupSize: 64})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	var int8, experts int
	for b, w := range e.run.(*cpuRunner).weights {
		if b.Expert {
			if w.Bits != 4 || !w.Q4Group64 {
				t.Fatal(b.Name, w.Bits)
			}
			experts++
		} else if w.Bits == 8 {
			if precisionGroup(b.Name) != "shared-mixer" {
				t.Fatal(b.Name)
			}
			int8++
		}
	}
	if int8 == 0 || experts == 0 {
		t.Fatal(int8, experts)
	}
	original, err := Open(src, Options{CacheDir: "-"})
	if err != nil {
		t.Fatal(err)
	}
	defer original.Close()
	fetch := func(e *Engine) []float32 {
		table := e.run.(*cpuRunner).p.Table
		ids := []int{1, 2, 4, 8, 11, 15, 21, 70}
		values := make([]float32, e.cfg.Hidden*len(ids))
		if err := table.NewSession().Fetch(values, ids, 0); err != nil {
			t.Fatal(err)
		}
		return values
	}
	ref, got := fetch(original), fetch(e)
	var diff, norm float64
	for i, v := range ref {
		diff += float64((v - got[i]) * (v - got[i]))
		norm += float64(v * v)
	}
	if rel := math.Sqrt(diff / norm); !(rel > 0 && rel < maxError) {
		t.Fatalf("relative table error %g", rel)
	}
}

func TestPackAuto(t *testing.T) {
	src := qFixture(t)
	stats, err := Inspect(src)
	if err != nil {
		t.Fatal(err)
	}
	o := PackOptions{Bits: 4, Profile: "auto", BudgetBytes: stats.WeightBytes4 + 24000, Calibration: "Private example for the precision trial.", CacheDir: filepath.Join(t.TempDir(), "unused")}
	out, r := packFixture(t, src, o)
	c := r.Calibration
	if c == nil || len(c.Trials) < 3 || c.SelectedKL > c.BaseKL || c.BaseKL <= 0 || c.ReferenceWeightBytes != stats.WeightBytes8Experts4 || r.WeightBytes > o.BudgetBytes {
		t.Fatal(r, c)
	}
	data, err := os.ReadFile(filepath.Join(out, checkpoint.ManifestName))
	if err != nil || strings.Contains(string(data), o.Calibration) {
		t.Fatal("calibration text leaked", err)
	}
	if _, err := os.Stat(o.CacheDir); !os.IsNotExist(err) {
		t.Fatal("cache created during calibration")
	}
	o.DryRun = true
	o.BudgetBytes = stats.WeightBytes4 - 1
	if _, err := Pack(context.Background(), src, "", o); err == nil {
		t.Fatal("accepted an impossible budget")
	}
	o.BudgetBytes = stats.WeightBytes8Experts4
	full, err := Pack(context.Background(), src, "", o)
	if err != nil || full.WeightBytes != o.BudgetBytes || full.Calibration.SelectedKL != 0 || len(full.Int8Groups) == 0 {
		t.Fatal(full, err)
	}
}

func TestPackAutoGemma(t *testing.T) {
	for _, moe := range []bool{false, true} {
		src := gemmaFixture(t, moe, false)
		stats, err := Inspect(src)
		if err != nil {
			t.Fatal(err)
		}
		high := stats.WeightBytes8
		if moe {
			high = stats.WeightBytes8Experts4
		}
		out, r := packFixture(t, src, PackOptions{
			Bits: 4, Profile: "auto", Calibration: "A small example. こんにちは",
			BudgetBytes: (stats.WeightBytes4 + high) / 2, CacheDir: "-",
		})
		c := r.Calibration
		if c == nil || c.ReferenceWeightBytes != high || c.SelectedKL > c.BaseKL || r.WeightBytes > c.BudgetBytes {
			t.Fatalf("MoE %v: %+v", moe, r)
		}
		loaded, err := Inspect(out)
		if err != nil || loaded.StoredWeightBytes != r.WeightBytes || !loaded.Supported || !loaded.Image {
			t.Fatal(loaded, err)
		}
	}
}

func TestPackRefusals(t *testing.T) {
	src := qFixture(t)
	ctx := context.Background()
	for _, o := range []PackOptions{
		{Bits: 3}, {Table: "unknown"}, {Bits: 4, Profile: "custom"}, {Bits: 0, Profile: "balanced"}, {Bits: 4, Profile: "auto"},
		{Bits: 4, BudgetBytes: 1}, {Bits: 8, ExpertGroupSize: 64}, {Bits: 4, ExpertBits: 3},
	} {
		o.DryRun = true
		if _, err := Pack(ctx, src, "", o); err == nil {
			t.Errorf("accepted %+v", o)
		}
	}
	for _, dir := range []string{gemmaFixture(t, false, false), gemmaFixture(t, true, true), museFixture(t)} {
		if _, err := Pack(ctx, dir, "", PackOptions{DryRun: true, Bits: 4, Table: "fp8"}); err == nil {
			t.Fatalf("accepted %s", dir)
		}
	}
	if _, err := Pack(ctx, src, src, PackOptions{}); err == nil {
		t.Fatal("accepted existing output")
	}
	parent := t.TempDir()
	cancelCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	_, err := Pack(cancelCtx, src, filepath.Join(parent, "out"), PackOptions{Bits: 4, Progress: func(int64, int64) { cancel() }})
	if !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	files, err := os.ReadDir(parent)
	if err != nil || len(files) != 0 {
		t.Fatal("partial export", files, err)
	}
	out, _ := packFixture(t, src, PackOptions{Bits: 8})
	if _, err := Pack(ctx, out, "", PackOptions{DryRun: true}); err == nil {
		t.Fatal("accepted package as input")
	}
	if err := VerifyPack(ctx, src); err == nil {
		t.Fatal("verified raw model as package")
	}
	s, err := checkpoint.Open(out)
	if err != nil {
		t.Fatal(err)
	}
	b := s.Tensors["lm_head.weight"]
	f, err := os.OpenFile(b.File, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	var data [1]byte
	if _, err = f.ReadAt(data[:], b.Offset); err != nil {
		t.Fatal(err)
	}
	data[0] ^= 1
	if _, err = f.WriteAt(data[:], b.Offset); err != nil {
		t.Fatal(err)
	}
	f.Close()
	if err := VerifyPack(ctx, out); err == nil || !strings.Contains(err.Error(), "lm_head") {
		t.Fatal(err)
	}
	if _, err := Open(out, Options{}); err == nil || !strings.Contains(err.Error(), "checksum") {
		t.Fatal(err)
	}
}

func TestPackVerifyLazyTableAndAssets(t *testing.T) {
	out, _ := packFixture(t, qFixture(t), PackOptions{Bits: 4, Table: "int4", CacheDir: "-"})
	s, err := checkpoint.Open(out)
	if err != nil {
		t.Fatal(err)
	}
	flip := func(path string, offset int64) {
		t.Helper()
		f, err := os.OpenFile(path, os.O_RDWR, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		var data [1]byte
		if _, err := f.ReadAt(data[:], offset); err != nil {
			t.Fatal(err)
		}
		data[0] ^= 1
		if _, err := f.WriteAt(data[:], offset); err != nil {
			t.Fatal(err)
		}
	}
	asset := filepath.Join(out, "tokenizer.json")
	flip(asset, 0)
	if _, err := Open(out, Options{}); err == nil || !strings.Contains(err.Error(), "checksum") {
		t.Fatal("edited tokenizer", err)
	}
	flip(asset, 0)
	for name, tensor := range s.Tensors {
		if strings.Contains(name, "ngram_embedding.shard_") {
			flip(tensor.File, tensor.Offset+tensor.Size-1)
			// Opening an artifact must not read gigabytes of lazy table
			// data. Explicit verification must catch even the last byte.
			e, err := Open(out, Options{})
			if err != nil {
				t.Fatal(err)
			}
			e.Close()
			if err := VerifyPack(context.Background(), out); err == nil || !strings.Contains(err.Error(), name) {
				t.Fatal("corrupt lexical table", err)
			}
			return
		}
	}
	t.Fatal("no table shard found")
}

func TestPackDestinationAppears(t *testing.T) {
	parent := t.TempDir()
	dst := filepath.Join(parent, "model")
	created := false
	_, err := Pack(context.Background(), qFixture(t), dst, PackOptions{
		Bits: 4, CacheDir: "-",
		Progress: func(_, _ int64) {
			if !created {
				// A second writer claims this name during conversion.
				if err := os.Mkdir(dst, 0700); err != nil {
					t.Fatal(err)
				}
				created = true
			}
		},
	})
	if err == nil || !strings.Contains(err.Error(), "already exists") {
		t.Fatal(err)
	}
	if dirs, err := os.ReadDir(parent); err != nil || len(dirs) != 1 || dirs[0].Name() != "model" {
		t.Fatal("staging directory left behind", dirs, err)
	}
	if files, err := os.ReadDir(dst); err != nil || len(files) != 0 {
		t.Fatal("replaced existing directory", files, err)
	}
}

func TestPackSessionIdentity(t *testing.T) {
	// Hold the path, file sizes, timestamps and nominal bits constant.
	// Two different assignments or table formats must not share histories.
	dir := t.TempDir()
	o := Options{SessionCacheDir: t.TempDir(), SessionDiskBytes: 1 << 20, Bits: 4}
	key := func(id string) [32]byte {
		d, err := openSessionDisk(dir, o, &PackageInfo{ID: id, Bits: 4})
		if err != nil {
			t.Fatal(err)
		}
		return d.model
	}
	a, b := strings.Repeat("a", 64), strings.Repeat("b", 64)
	if key(a) != key(a) || key(a) == key(b) {
		t.Fatal("session cache identity did not track package content")
	}
}

func TestGPUPackage(t *testing.T) {
	backend := os.Getenv("WINGMAN_TEST_GPU")
	if backend == "" {
		t.Skip("set WINGMAN_TEST_GPU for native parity")
	}
	t.Run("mtp", func(t *testing.T) {
		src := t.TempDir()
		if err := testmodel.MTP(src); err != nil {
			t.Fatal(err)
		}
		out, _ := packFixture(t, src, PackOptions{Bits: 8, ExpertBits: 4, ExpertGroupSize: 64, CacheDir: "-"})
		probe := func(dir string, o Options) (string, Chunk) {
			t.Helper()
			o.Backend, o.MTP, o.CacheDir = backend, true, "-"
			e, err := Open(dir, o)
			if err != nil {
				t.Fatal(err)
			}
			defer e.Close()
			text, done, err := collect(e, Request{Prompt: "Speculation", MaxTokens: 10})
			if err != nil || done.Speculation.Verifications == 0 {
				t.Fatal(done, err)
			}
			return text, done
		}
		want, a := probe(src, Options{Bits: 8, ExpertBits: 4, ExpertGroupSize: 64})
		if err := os.RemoveAll(src); err != nil {
			t.Fatal(err)
		}
		got, b := probe(out, Options{})
		if got != want || a.Speculation != b.Speculation {
			t.Fatal(got, want, a, b)
		}
	})
	models := []string{qFixture(t), gemmaFixture(t, false, false), gemmaFixture(t, true, false)}
	for i, dir := range models {
		o := PackOptions{Bits: 4, CacheDir: "-"}
		if i != 1 {
			o.ExpertGroupSize = 64
		}
		if i == 0 {
			o.Profile = "balanced"
			o.Table = "int4"
		}
		out, _ := packFixture(t, dir, o)
		ref, err := Open(out, Options{})
		if err != nil {
			t.Fatal(err)
		}
		defer ref.Close()
		opt := Options{Backend: backend}
		if i != 1 {
			opt.ExpertCacheBytes = 1 << 16
		}
		device, err := Open(out, opt)
		if err != nil {
			t.Fatal(err)
		}
		checkDevice(t, device.run, ref.run, ref.cfg, 4, 1e-3, 32)
		device.Close()
	}
}

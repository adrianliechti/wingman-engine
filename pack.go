package engine

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/vision"
)

// PackageInfo describes the fixed precision of a standalone model.
type PackageInfo = checkpoint.PackageInfo

// IsPackage reports whether a model has a Wingman manifest, so clients can
// default to its stored precision. Open and Inspect validate the manifest.
func IsPackage(name string) bool {
	dir, err := ModelPath(name)
	if err != nil {
		return false
	}
	_, err = os.Lstat(filepath.Join(dir, checkpoint.ManifestName))
	return err == nil
}

// PackOptions controls offline conversion of a floating-point Gemma 4 or
// Qwen4 snapshot. Like Options, zero Bits keeps eligible dense weights as-is.
type PackOptions struct {
	Bits, ExpertBits, ExpertGroupSize int
	CacheDir                          string // read existing packs only, "-" disables
	Revision                          string // optional provenance for the source snapshot
	Table                             string // Qwen4 lexical table: bf16 (default), fp8 or int4
	Profile                           string // uniform, balanced or auto
	BudgetBytes                       int64  // target decoder weight budget for auto
	Calibration                       string // representative raw text for auto
	Backend                           string // calibration only
	DryRun                            bool
	Progress                          func(written, total int64)
}

// PackReport separates the target decoder from storage needed to preserve
// all capabilities, including the vision tower and any optional predictor.
type PackReport struct {
	Architecture                                 string
	SourceBytes, WeightBytes, DiskEmbeddingBytes int64
	OutputBytes                                  int64
	Tensors, PackedTensors, Shards               int
	Bits, ExpertBits, ExpertGroupSize            int
	Table                                        string             `json:",omitempty"`
	Int8Groups                                   []string           `json:",omitempty"`
	Calibration                                  *CalibrationReport `json:",omitempty"`
	Output, ID                                   string             `json:",omitempty"`
}

func usePackage(o *Options, m *PackageInfo) error {
	if o.Bits != 0 && o.Bits != m.Bits || o.ExpertBits != 0 && o.ExpertBits != m.ExpertBits || o.ExpertGroupSize != 0 && o.ExpertGroupSize != m.ExpertGroupSize {
		return fmt.Errorf("weight options conflict with the package (bits %d, expert bits %d, expert group %d), use zero to keep the stored layout", m.Bits, m.ExpertBits, m.ExpertGroupSize)
	}
	o.Bits, o.ExpertBits, o.ExpertGroupSize = m.Bits, m.ExpertBits, m.ExpertGroupSize
	o.CacheDir = ""
	return nil
}

// Group coupled projections together. Routed experts keep one uniform
// layout for all layers, as required by the GPU expert cache.
func precisionGroup(name string) string {
	switch {
	case strings.HasSuffix(name, "embed_tokens.weight"):
		return "embedding"
	case name == "lm_head.weight":
		return "output"
	case strings.Contains(name, ".linear_attn."):
		return "linear-attention"
	case strings.Contains(name, ".self_attn."):
		return "attention"
	case strings.Contains(name, ".mlp.shared_expert."), strings.Contains(name, ".ple."), strings.HasSuffix(name, "input_mix_weight_up.weight"):
		return "shared-mixer"
	default:
		return "feed-forward"
	}
}

func encoding(b *graph.Buffer, m *PackageInfo) checkpoint.Encoding {
	if b.Name == "" || b.Vector || b.Keep || !b.Tensor.Eligible() {
		return checkpoint.Encoding{}
	}
	bits := m.Bits
	if b.Expert {
		bits = m.ExpertBits
	} else if slices.Contains(m.Int8Groups, precisionGroup(b.Name)) {
		bits = 8
	}
	if bits == 0 {
		return checkpoint.Encoding{}
	}
	group := 64
	if bits == 4 {
		group = 32
		if b.Expert {
			group = m.ExpertGroupSize
		}
	}
	return checkpoint.Encoding{Bits: bits, Group: group}
}

func validateAssignments(p *graph.Program, s *checkpoint.Snapshot) error {
	m := s.Package
	if m == nil {
		return nil
	}
	if p.Config.Type != "gemma4" && p.Config.Type != "qwen4_moe" || (m.Table != "") != (p.Table != nil) {
		return errors.New("unsupported Wingman package architecture")
	}
	hasExperts := false
	seen := map[string]bool{}
	for _, b := range p.Buffers {
		if b.Name == "" {
			continue
		}
		hasExperts = hasExperts || b.Expert
		want := encoding(b, m)
		if b.Packed != nil || want.Bits != b.Tensor.StoredBits() || b.Tensor.Q4Group64 != (want.Bits == 4 && want.Group == 64) {
			return fmt.Errorf("inconsistent package layout for %s", b.Name)
		}
		if want.Bits == 8 && !b.Expert {
			seen[precisionGroup(b.Name)] = true
		}
	}
	if !hasExperts && m.ExpertBits != 0 || hasExperts && m.Bits != 0 && m.ExpertBits == 0 {
		return errors.New("invalid package expert precision")
	}
	for i, name := range m.Int8Groups {
		if !seen[name] || m.Bits != 4 || i > 0 && m.Int8Groups[i-1] >= name {
			return fmt.Errorf("invalid INT8 group %q", name)
		}
	}
	return nil
}

func packageInfo(dir string, c config, o PackOptions) (PackageInfo, error) {
	m := PackageInfo{Source: filepath.Base(filepath.Clean(dir)), Revision: o.Revision, Bits: o.Bits, Table: o.Table}
	if c.Jina != "" || c.Q4 == nil && c.Gemma == nil || c.modelOpt() {
		return m, errors.New("packing requires an original floating-point Qwen4 or Gemma 4 snapshot")
	}
	if o.Bits != 0 && o.Bits != 4 && o.Bits != 8 {
		return m, errors.New("bits must be 0, 4 or 8")
	}
	hasExperts := c.Q4 != nil || c.Gemma.MoE
	if err := validateExperts(Options{Bits: o.Bits, ExpertBits: o.ExpertBits, ExpertGroupSize: o.ExpertGroupSize}, hasExperts); err != nil {
		return m, err
	}
	if hasExperts {
		m.ExpertBits = o.ExpertBits
		if m.ExpertBits == 0 {
			m.ExpertBits = m.Bits
		}
		if m.ExpertBits == 4 {
			m.ExpertGroupSize = max(32, o.ExpertGroupSize)
		}
	}
	if o.Table != "" && c.Q4 == nil {
		return m, errors.New("lexical table options require Qwen4")
	}
	if c.Q4 != nil {
		switch o.Table {
		case "":
			m.Table = "bf16"
		case "bf16", "fp8", "int4":
		default:
			return m, errors.New("Qwen4 table must be bf16, fp8 or int4")
		}
	}
	if o.Profile != "auto" && (o.BudgetBytes != 0 || o.Calibration != "" || o.Backend != "") {
		return m, errors.New("calibration, backend and budget require the auto profile")
	}
	switch o.Profile {
	case "", "uniform":
	case "balanced":
		if c.Q4 == nil || o.Bits != 4 {
			return m, errors.New("balanced requires Qwen4 and 4-bit dense weights")
		}
		m.Int8Groups = []string{"shared-mixer"}
	case "auto":
		if o.Bits != 4 || o.BudgetBytes <= 0 || strings.TrimSpace(o.Calibration) == "" {
			return m, errors.New("auto requires 4-bit dense weights, a positive decoder weight budget and calibration text")
		}
	default:
		return m, fmt.Errorf("unknown packing profile %q", o.Profile)
	}
	return m, nil
}

// Pack builds and verifies a relocatable model in a fresh directory. The
// output is a filesystem path, never a shared snapshot or cache key.
func Pack(ctx context.Context, dir, output string, o PackOptions) (PackReport, error) {
	var r PackReport
	if err := ctx.Err(); err != nil {
		return r, err
	}
	if !o.DryRun {
		if output == "" {
			return r, errors.New("packing requires a new output directory")
		}
		output = filepath.Clean(output)
		if err := newOutput(output); err != nil {
			return r, err
		}
	}
	dir, err := ModelPath(dir)
	if err != nil {
		return r, err
	}
	c, err := readConfig(dir)
	if err != nil {
		return r, err
	}
	m, err := packageInfo(dir, c, o)
	if err != nil {
		return r, err
	}
	if err := c.validate(); err != nil {
		return r, err
	}
	s, err := checkpoint.Open(dir)
	if err != nil {
		return r, err
	}
	if s.Package != nil {
		return r, errors.New("cannot repack a Wingman package")
	}
	limit := min(4096, c.MaxLen)
	p, err := planModel(c, s, limit)
	if err != nil {
		return r, err
	}
	if _, err := vision.New(c.Type, c.Hidden, c.Vision, s); err != nil {
		return r, fmt.Errorf("vision: %w", err)
	}
	if o.CacheDir == "" {
		o.CacheDir, err = WeightsDir()
		if err != nil {
			return r, err
		}
	} else if o.CacheDir == "-" {
		o.CacheDir = ""
	}
	if o.Profile == "auto" {
		r.Calibration, err = calibrate(ctx, dir, c, s, p, &m, o)
		if err != nil {
			return r, err
		}
	}
	r.Architecture, r.SourceBytes = c.Type, s.Size
	r.Bits, r.ExpertBits, r.ExpertGroupSize = m.Bits, m.ExpertBits, m.ExpertGroupSize
	r.Int8Groups, r.Table = m.Int8Groups, m.Table
	r.WeightBytes = decoderBytes(p, &m)
	var table string
	if p.Table != nil {
		table = fmt.Sprintf("model.language_model.layers.%d.ple.ple_embedding.ngram_embedding.", c.Q4.PLE[0]-1)
	}
	if c.Q4 != nil && c.Q4.MTPLayers > 0 {
		p, err = c.Q4.PlanMTP(c.Config, s, limit)
		if err != nil {
			return r, fmt.Errorf("predictor: %w", err)
		}
	}
	enc := make(map[string]checkpoint.Encoding)
	for _, b := range p.Buffers {
		if e := encoding(b, &m); e.Bits != 0 {
			enc[b.Name] = e
		}
	}
	x, err := checkpoint.PlanExport(dir, s, m, enc, table)
	if err != nil {
		return r, err
	}
	r.Tensors, r.DiskEmbeddingBytes = x.Tensors(), x.TableBytes
	r.PackedTensors, r.Shards, r.OutputBytes = x.Packed, x.Shards, x.TotalBytes
	if o.DryRun {
		return r, nil
	}
	parent := filepath.Dir(output)
	if err := os.MkdirAll(parent, 0755); err != nil {
		return r, err
	}
	if err := checkPackSpace(parent, r.OutputBytes); err != nil {
		return r, err
	}
	if _, err := c.loadTokenizer(dir); err != nil {
		return r, fmt.Errorf("tokenizer: %w", err)
	}
	staging, err := os.MkdirTemp(parent, ".wingman-pack-*")
	if err != nil {
		return r, err
	}
	defer os.RemoveAll(staging)
	if err = x.Write(ctx, staging, o.CacheDir, o.Progress); err != nil {
		return r, err
	}
	abs, err := filepath.Abs(staging)
	if err != nil {
		return r, err
	}
	if err = VerifyPack(ctx, abs); err != nil {
		return r, fmt.Errorf("verifying package: %w", err)
	}
	if err = newOutput(output); err != nil {
		return r, err
	}
	if err = ctx.Err(); err != nil {
		return r, err
	}
	if err = os.Rename(staging, output); err != nil {
		return r, err
	}
	r.ID, r.Output = x.ID(), output
	return r, nil
}

func newOutput(path string) error {
	if _, err := os.Lstat(path); err == nil {
		return fmt.Errorf("output already exists: %s", path)
	} else if !os.IsNotExist(err) {
		return err
	}
	return nil
}

func decoderBytes(p *graph.Program, m *PackageInfo) int64 {
	var n int64
	for _, b := range p.Buffers {
		if b.Name == "" {
			continue
		}
		if b.Vector {
			n += int64(b.N) * 4
			continue
		}
		e := encoding(b, m)
		t := b.Tensor
		t.Q4Group64 = e.Bits == 4 && e.Group == 64
		n += t.Bytes(e.Bits)
	}
	return n
}

// VerifyPack checks the standalone artifact without a cache or original
// snapshot. It reads all tensor data, even unused vision and predictor weights.
func VerifyPack(ctx context.Context, dir string) error {
	dir, err := ModelPath(dir)
	if err != nil {
		return err
	}
	s, err := checkpoint.Open(dir)
	if err != nil {
		return err
	}
	if s.Package == nil {
		return errors.New("expected a Wingman package")
	}
	c, err := readConfig(dir)
	if err != nil {
		return err
	}
	if err := c.validate(); err != nil {
		return err
	}
	if c.Jina != "" || c.modelOpt() || c.Q4 == nil && c.Gemma == nil {
		return errors.New("unsupported Wingman package architecture")
	}
	p, err := planModel(c, s, min(4096, c.MaxLen))
	if err != nil {
		return err
	}
	if c.Q4 != nil && c.Q4.MTPLayers > 0 {
		p, err = c.Q4.PlanMTP(c.Config, s, min(4096, c.MaxLen))
		if err != nil {
			return err
		}
	}
	if err := validateAssignments(p, s); err != nil {
		return err
	}
	if _, err := c.loadTokenizer(dir); err != nil {
		return err
	}
	if _, err := vision.New(c.Type, c.Hidden, c.Vision, s); err != nil {
		return err
	}
	if p.Table != nil {
		if err := p.Table.Open(); err != nil {
			return err
		}
		p.Table.Close()
	}
	return s.Verify(ctx)
}

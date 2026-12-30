package engine

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"unicode/utf8"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
)

// MaxCalibrationBytes bounds tokenizer work before taking the first 256 tokens.
const MaxCalibrationBytes = 64 << 10

// CalibrationReport compares dense precision assignments with an INT8
// dense reference. All passes use the same expert layout and source table.
type CalibrationReport struct {
	Backend                           string
	BudgetBytes, ReferenceWeightBytes int64
	Tokens, Positions                 int
	BaseKL, SelectedKL                float64
	Trials                            []PrecisionTrial
}

// PrecisionTrial reports mean KL(reference || trial) in nats per position.
type PrecisionTrial struct {
	Int8Groups  []string
	WeightBytes int64
	KL          float64
}

func calibrate(ctx context.Context, dir string, c config, s *checkpoint.Snapshot, p *graph.Program, m *PackageInfo, o PackOptions) (*CalibrationReport, error) {
	base := decoderBytes(p, m)
	if o.BudgetBytes < base {
		return nil, fmt.Errorf("decoder weight budget %d is below the minimum %d bytes", o.BudgetBytes, base)
	}
	if o.Backend == "" {
		o.Backend = "cpu"
	}
	if o.Backend != "cpu" && o.Backend != "cuda" && o.Backend != "metal" {
		return nil, fmt.Errorf("unknown calibration backend %q", o.Backend)
	}
	var groups []string
	for _, b := range p.Buffers {
		if !b.Expert && encoding(b, m).Bits == 4 {
			groups = append(groups, precisionGroup(b.Name))
		}
	}
	slices.Sort(groups)
	groups = slices.Compact(groups)
	tok, err := c.loadTokenizer(dir)
	if err != nil {
		return nil, err
	}
	prompt := o.Calibration
	if len(prompt) > MaxCalibrationBytes {
		end := MaxCalibrationBytes
		for end > 0 && !utf8.RuneStart(prompt[end]) {
			end--
		}
		prompt = prompt[:end]
	}
	if !utf8.ValidString(prompt) {
		return nil, errors.New("calibration text must be UTF-8")
	}
	e := Engine{cfg: c, tok: c.textTokenizer(tok)}
	ids, err := e.encode(Request{Prompt: prompt})
	if err != nil {
		return nil, err
	}
	ids = ids[:min(256, c.MaxLen, len(ids))]
	if len(ids) < 2 {
		return nil, errors.New("calibration text requires at least two tokens")
	}
	r := &CalibrationReport{Backend: o.Backend, BudgetBytes: o.BudgetBytes, Tokens: len(ids), Positions: min(32, len(ids))}
	high := *m
	high.Int8Groups = groups
	r.ReferenceWeightBytes = decoderBytes(p, &high)
	ref, _, err := calibrationRun(ctx, c, s, high, o, ids, r.Positions, nil)
	if err != nil {
		return nil, fmt.Errorf("INT8 reference: %w", err)
	}

	// Measure each affordable group in isolation. Rescore the proposed
	// combination because errors across groups need not be additive.
	best := PrecisionTrial{KL: math.Inf(1)}
	try := func(promote []string) error {
		trial := *m
		trial.Int8Groups = promote
		n := decoderBytes(p, &trial)
		if n > o.BudgetBytes {
			return nil
		}
		var kl float64
		if !slices.Equal(groups, promote) {
			_, kl, err = calibrationRun(ctx, c, s, trial, o, ids, r.Positions, ref)
			if err != nil {
				return fmt.Errorf("scoring %v: %w", promote, err)
			}
		}
		t := PrecisionTrial{Int8Groups: promote, WeightBytes: n, KL: kl}
		r.Trials = append(r.Trials, t)
		if kl < best.KL || kl == best.KL && n < best.WeightBytes {
			best = t
		}
		return nil
	}
	if err := try(nil); err != nil {
		return nil, err
	}
	r.BaseKL = best.KL
	if r.ReferenceWeightBytes <= o.BudgetBytes {
		if err := try(groups); err != nil {
			return nil, err
		}
	} else {
		for _, name := range groups {
			if err := try([]string{name}); err != nil {
				return nil, err
			}
		}
		if candidate := combineTrials(r.Trials, o.BudgetBytes); len(candidate) > 1 {
			if err := try(candidate); err != nil {
				return nil, err
			}
		}
	}
	m.Int8Groups, r.SelectedKL = best.Int8Groups, best.KL
	return r, nil
}

// At most six dense groups. Enumerating subsets avoids rounding the
// measured byte costs to a coarse budget grid.
func combineTrials(trials []PrecisionTrial, budget int64) []string {
	base, single := trials[0], trials[1:]
	var best []string
	var gain float64
	for mask := 1; mask < 1<<len(single); mask++ {
		n, score := base.WeightBytes, 0.0
		var candidate []string
		for j, t := range single {
			if mask&(1<<j) != 0 {
				n += t.WeightBytes - base.WeightBytes
				score += base.KL - t.KL
				candidate = append(candidate, t.Int8Groups[0])
			}
		}
		if n <= budget && score > gain {
			gain, best = score, candidate
		}
	}
	return best
}

// Feed identical tokens in every trial. Only the final positions need a
// full vocabulary projection. Keep just the reference logits between runs.
func calibrationRun(ctx context.Context, c config, s *checkpoint.Snapshot, m PackageInfo, o PackOptions, ids []int, positions int, ref [][]float32) ([][]float32, float64, error) {
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	p, err := planModel(c, s, len(ids))
	if err != nil {
		return nil, 0, err
	}
	for _, b := range p.Buffers {
		b.CalibrationBits = encoding(b, &m).Bits
	}
	opt := Options{Backend: o.Backend, Context: len(ids), Bits: m.Bits, ExpertBits: m.ExpertBits, ExpertGroupSize: m.ExpertGroupSize, KVBits: 32, CacheDir: o.CacheDir}
	newRunner := newCPU
	if opt.Backend != "cpu" {
		newRunner = newGPU
	}
	run, err := newRunner(p, opt)
	if err != nil {
		return nil, 0, err
	}
	defer run.Close()
	e := Engine{cfg: c}
	var rows [][]float32
	var kl float64
	start := 0
	for i := range positions {
		end := len(ids) - positions + i + 1
		logits, err := run.Forward(ctx, ids[start:end], start)
		if err != nil {
			return nil, 0, err
		}
		start = end
		e.softcap(logits)
		best := sample(logits, 0, nil)
		if len(logits) != c.Vocab || best < 0 {
			return nil, 0, errors.New("invalid calibration logits")
		}
		if ref == nil {
			rows = append(rows, slices.Clone(logits))
			continue
		}
		row := ref[i]
		a, b := logSumExp(row, sample(row, 0, nil)), logSumExp(logits, best)
		for j, v := range row {
			lp := float64(v) - a
			kl += math.Exp(lp) * (lp - (float64(logits[j]) - b))
		}
	}
	if math.IsNaN(kl) || math.IsInf(kl, 0) {
		return nil, 0, errors.New("non-finite calibration divergence")
	}
	return rows, max(0, kl/float64(positions)), nil
}

func logSumExp(scores []float32, best int) float64 {
	var sum float64
	peak := float64(scores[best])
	for _, v := range scores {
		sum += math.Exp(float64(v) - peak)
	}
	return math.Log(sum) + peak
}

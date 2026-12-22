package engine

import (
	"cmp"
	"context"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/kernels/sampling"
	"github.com/adrianliechti/wingman-engine/pkg/model"
)

func (r Request) validSampling() bool {
	if r.ModelSampling {
		return r.Temperature == 0 && r.TopK == 0 && r.TopP == 0 && r.MinP == 0 && r.PresencePenalty == 0
	}
	return r.Temperature >= 0 && !math.IsInf(r.Temperature, 0) && r.TopK >= 0 &&
		r.TopP >= 0 && r.TopP <= 1 && r.MinP >= 0 && r.MinP <= 1 &&
		r.PresencePenalty >= -2 && r.PresencePenalty <= 2
}

// The pinned Gemma, Muse and Inkling generation configs and the Qwen and
// Mistral model cards define these settings. Greedy stays the default.
func (e *Engine) samplingDefaults(r Request) Request {
	r.Temperature = 1
	switch {
	case e.cfg.Q4 != nil:
		r.TopK, r.TopP = 20, .95
		if r.effort() == "off" {
			r.Temperature, r.TopP, r.PresencePenalty = .7, .8, 1.5
		}
	case e.cfg.Muse != nil || e.cfg.Gemma != nil:
		r.TopK, r.TopP = 64, .95
	case e.cfg.M5 != nil:
		r.MinP = .005
	}
	return r
}

// Retain state only for this generation. The verifier calls draw for
// committed target positions in order, never for discarded proposals.
func (e *Engine) sampler(r Request) func([]float32) int {
	return e.newSampler(r, nil)
}

func (e *Engine) newSampler(r Request, constraint *structured) func([]float32) int {
	draw, _ := e.decodingSampler(r, constraint)
	return draw
}

// The first draw uses the cached prompt logits. Subsequent target steps
// share its random stream, consuming one uniform draw per sampled token.
func (e *Engine) decodingSampler(r Request, constraint *structured) (func([]float32) int, func(context.Context, int) (int, error)) {
	if r.ModelSampling {
		r = e.samplingDefaults(r)
	}
	rng := rand.New(rand.NewPCG(r.Seed, r.Seed+1))
	draw := e.hostSampler(r, constraint, rng)
	device, ok := e.run.(graph.TokenSampler)
	if !ok || !e.gpuSampling || constraint != nil || e.draftTokens > 0 {
		return draw, nil
	}
	p := graph.Sampling{TopK: r.TopK, Temperature: r.Temperature, TopP: r.TopP, MinP: r.MinP, Penalty: float32(r.PresencePenalty), Reset: true}
	if p.Temperature == 0 {
		p.TopK = 1
	} else if p.TopK > 128 || p.TopK == 0 && p.TopP > 0 && p.TopP < 1 || float32(p.Temperature) == 0 || p.Temperature > math.MaxFloat32 {
		return draw, nil
	}
	if m := e.cfg.Muse; m != nil {
		p.Cap, p.Scale = m.Cap, m.Multiplier/m.Cap
	}
	if g := e.cfg.Gemma; g != nil {
		p.Cap, p.Scale = g.Cap, 1/g.Cap
	}
	if m := e.cfg.Ink; m != nil {
		p.Cap, p.Scale = m.Cap, 1/m.Cap
	}
	return draw, func(ctx context.Context, token int) (int, error) {
		if p.Temperature > 0 {
			p.Uniform = rng.Float64()
		}
		e.protectWindow(1)
		id, err := device.ForwardToken(ctx, token, len(e.prefix), p)
		if err == nil {
			e.record([]int{token}, 1)
			p.Reset = false
		}
		return id, err
	}
}

func (e *Engine) hostSampler(r Request, constraint *structured, rng *rand.Rand) func([]float32) int {
	filtered := r.Temperature != 0 && (r.TopK > 0 || r.TopP > 0 && r.TopP < 1)
	if constraint == nil && !filtered && r.PresencePenalty == 0 && r.MinP == 0 {
		return func(logits []float32) int { return e.draw(logits, r.Temperature, rng) }
	}
	seen := make(map[int]struct{})
	var shortlist []tokenCandidate
	// A presence penalty can change the ranking after capping. Use the
	// raw cutoff only when the same transform applies to every token.
	var transform func(float32) float32
	if filtered && r.PresencePenalty == 0 && r.TopK > 0 && r.TopK <= 128 {
		if m := e.cfg.Muse; m != nil {
			transform = model.SoftcapFunc(m.Multiplier, m.Cap)
		} else if m := e.cfg.Gemma; m != nil {
			transform = model.SoftcapFunc(1, m.Cap)
		} else if m := e.cfg.Ink; m != nil {
			transform = model.SoftcapFunc(1, m.Cap)
		}
	}
	return func(logits []float32) int {
		if transform == nil {
			e.softcap(logits)
		}
		for id := range seen {
			logits[id] -= float32(r.PresencePenalty)
		}
		var id int
		if constraint != nil && r.Temperature == 0 {
			id = constraint.greedy(logits)
		} else if filtered {
			shortlist = filterAllowed(shortlist[:0], logits, r, transform, constraint)
			id = sampleCandidates(shortlist, rng)
		} else {
			if constraint != nil {
				// Mask after softcapping so -Inf cannot become a finite score.
				for id := range logits {
					if !constraint.allowed(id) {
						logits[id] = float32(math.Inf(-1))
					}
				}
			}
			// With only min-p, a logit cutoff avoids sorting the vocabulary.
			if r.MinP > 0 && r.Temperature > 0 {
				minimum := float64(slices.Max(logits)) + r.Temperature*math.Log(r.MinP)
				for i, v := range logits {
					if float64(v) < minimum {
						logits[i] = float32(math.Inf(-1))
					}
				}
			}
			id = sample(logits, r.Temperature, rng)
		}
		if id >= 0 && r.PresencePenalty != 0 {
			seen[id] = struct{}{}
		}
		return id
	}
}

type tokenCandidate struct {
	id    int
	value float64
}

// Break ties by ascending token ID, including at the top-k cutoff.
func compareTokens(a, b tokenCandidate) int {
	if a.value != b.value {
		return cmp.Compare(b.value, a.value)
	}
	return cmp.Compare(a.id, b.id)
}

func filterLogits(out []tokenCandidate, logits []float32, r Request, transform func(float32) float32) []tokenCandidate {
	return filterAllowed(out, logits, r, transform, nil)
}

func filterAllowed(out []tokenCandidate, logits []float32, r Request, transform func(float32) float32, constraint *structured) []tokenCandidate {
	// Keep a small sorted shortlist for the recommended K values.
	// Unrestricted nucleus sampling needs a full sort instead.
	k := r.TopK
	short := k > 0 && k <= 128
	var cutoff float32
	for id, x := range logits {
		// A lower raw score cannot beat the last retained token. A tie
		// also loses because we visit IDs in order. A higher raw score
		// may still round to a tie, so compare the transformed values too.
		if short && len(out) == k && x <= cutoff {
			continue
		}
		if constraint != nil && !constraint.allowed(id) {
			continue
		}
		if transform != nil {
			x = transform(x)
		}
		v := float64(x)
		if math.IsNaN(v) || math.IsInf(v, 1) {
			return nil
		}
		if math.IsInf(v, -1) {
			continue
		}
		item := tokenCandidate{id, v}
		if !short {
			out = append(out, item)
			continue
		}
		if len(out) == k {
			if v <= out[k-1].value {
				continue
			}
			out = out[:k-1]
		}
		i, _ := slices.BinarySearchFunc(out, item, compareTokens)
		out = slices.Insert(out, i, item)
		if len(out) == k {
			cutoff = logits[out[k-1].id]
		}
	}
	if len(out) == 0 {
		return nil
	}
	if !short {
		slices.SortFunc(out, compareTokens)
		if k > 0 && k < len(out) {
			out = out[:k]
		}
	}
	peak := out[0].value
	var total float64
	for i, c := range out {
		mass := math.Exp((c.value - peak) / r.Temperature)
		if mass < r.MinP || mass == 0 {
			out = out[:i]
			break
		}
		total += mass
		out[i].value = total
	}
	if r.TopP > 0 && r.TopP < 1 {
		target := r.TopP * total
		for i, c := range out {
			if c.value >= target {
				return out[:i+1]
			}
		}
	}
	return out
}

func sampleCandidates(items []tokenCandidate, rng *rand.Rand) int {
	if len(items) == 0 {
		return -1
	}
	threshold := rng.Float64() * items[len(items)-1].value
	for _, c := range items {
		if c.value > threshold {
			return c.id
		}
	}
	return items[len(items)-1].id
}

func (e *Engine) softcap(logits []float32) {
	if g := e.cfg.Gemma; g != nil {
		model.Softcap(logits, 1, g.Cap)
	}
	if m := e.cfg.Ink; m != nil {
		model.Softcap(logits, 1, m.Cap)
	}
	if m := e.cfg.Muse; m != nil {
		m.Softcap(logits)
	}
}

// Greedy selection can compare only the maxima before softcapping.
func (e *Engine) draw(logits []float32, temperature float64, rng *rand.Rand) int {
	if temperature == 0 {
		if g := e.cfg.Gemma; g != nil {
			return model.GreedyCapped(logits, 1, g.Cap)
		}
		if m := e.cfg.Ink; m != nil {
			return model.GreedyCapped(logits, 1, m.Cap)
		}
		if m := e.cfg.Muse; m != nil {
			return m.Greedy(logits)
		}
	} else {
		e.softcap(logits)
	}
	return sample(logits, temperature, rng)
}

func sample(logits []float32, temperature float64, rng *rand.Rand) int {
	best := sampling.Greedy(logits)
	if best < 0 || temperature == 0 {
		return best
	}
	high := logits[best]
	var sum float64
	for i, x := range logits {
		logits[i] = float32(math.Exp(float64(x-high) / temperature))
		sum += float64(logits[i])
	}
	mark := rng.Float64() * sum
	for i, p := range logits {
		mark -= float64(p)
		if mark < 0 {
			return i
		}
	}
	return best
}

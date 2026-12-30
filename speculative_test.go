package engine

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/testgraph"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
	"github.com/adrianliechti/wingman-engine/pkg/model/mistral"
)

// Scripted logits depend only on position, so the same seed must produce
// exactly the same tokens at any draft width, even after a rejection.
type scriptedPredictor struct {
	graph.Executor
	vocab     int
	wrong     int
	eosAt     int
	random    bool
	stop      context.CancelFunc
	committed []int
	saved     []int
	guesses   []int
	fail      bool
}

func (p *scriptedPredictor) Checkpoint(save bool) error {
	if save {
		p.saved = slices.Clone(p.committed)
	} else {
		p.committed = slices.Clone(p.saved)
	}
	return nil
}

func (p *scriptedPredictor) logits(pos int) []float32 {
	scores := make([]float32, p.vocab)
	if pos == p.eosAt {
		scores[257] = 100
		return scores
	}
	scores['a'+pos%26] = 100
	if p.random {
		scores['A'+pos%26] = 99.9
	}
	return scores
}

func (p *scriptedPredictor) Forward(_ context.Context, ids []int, pos int) ([]float32, error) {
	p.committed = append(p.committed[:pos], ids...)
	return p.logits(pos + len(ids) - 1), nil
}
func (p *scriptedPredictor) Propose(_ context.Context, prefix []int, last, n int) ([]int, error) {
	if !slices.Equal(prefix, p.committed) {
		return nil, fmt.Errorf("predictor saw stale prefix %v, expected %v", prefix, p.committed)
	}
	ids := make([]int, n)
	for i := range ids {
		ids[i] = sample(p.logits(len(prefix)+i), 0, nil)
		if i == p.wrong {
			ids[i] = '!'
		}
	}
	return ids, nil
}
func (p *scriptedPredictor) Verify(_ context.Context, ids []int, pos int) ([]float32, error) {
	if p.stop != nil {
		p.stop()
	}
	if p.fail {
		return nil, errors.New("verification failed")
	}
	var rows []float32
	for i := range ids {
		rows = append(rows, p.logits(pos+i)...)
	}
	p.guesses = slices.Clone(ids)
	return rows, nil
}
func (p *scriptedPredictor) Commit(used, written int) error {
	if written != len(p.guesses) || used < 1 || used > written {
		return errors.New("invalid commit")
	}
	p.committed = append(p.committed, p.guesses[:used]...)
	return nil
}

func scripted(t *testing.T, n int) (*Engine, *scriptedPredictor) {
	t.Helper()
	e := fixture(t, Options{})
	p := &scriptedPredictor{Executor: e.run, vocab: e.cfg.Vocab, wrong: -1, eosAt: -1}
	e.run, e.draftTokens = p, n
	return e, p
}

type branchedPredictor struct {
	*scriptedPredictor
	kept     []uint8
	failKeep bool
}

func (p *branchedPredictor) VerifyTree(ctx context.Context, token, pos, n int) ([]int, []uint8, []float32, error) {
	ids := []int{token, 'a', 'b', 'c'}
	_, err := p.Verify(ctx, ids, pos)
	return ids, []uint8{0, 0, 0, 2}, make([]float32, len(ids)*p.vocab), err
}

func (p *branchedPredictor) KeepPath(pos int, path []uint8) error {
	if p.failKeep {
		return errors.New("failed to compact")
	}
	p.kept = slices.Clone(path)
	for i, row := range path {
		p.guesses[i] = p.guesses[row]
	}
	return nil
}

func TestVerifyBranch(t *testing.T) {
	for _, tc := range []struct {
		draws    []int
		path     []uint8
		accepted int
	}{
		{[]int{'b', 'c', 'd'}, []uint8{0, 2, 3}, 2},
		{[]int{'b', 'x'}, []uint8{0, 2}, 1},
		{[]int{'a', 'c'}, []uint8{0, 1}, 1}, // c belongs to the other branch.
		{[]int{'x'}, []uint8{0}, 0},
	} {
		e, base := scripted(t, 3)
		p := &branchedPredictor{scriptedPredictor: base}
		e.run, e.draftTree = p, true
		e.prefix = make([]int, 64)
		e.slots, e.window = 65, 32
		base.committed = slices.Clone(e.prefix)
		var stats Speculation
		i := 0
		out, err := e.speculate(context.Background(), '!', 4, func(scores []float32) int {
			id := tc.draws[i]
			i++
			return id
		}, &stats)
		want := append([]int{'!'}, tc.draws[:len(tc.draws)-1]...)
		if err != nil || !slices.Equal(out, tc.draws) || !slices.Equal(p.kept, tc.path) ||
			!slices.Equal(e.prefix[64:], want) || !slices.Equal(base.committed, e.prefix) ||
			stats != (Speculation{Proposed: 3, Accepted: tc.accepted, Verifications: 1}) || e.rewindFloor != 34 {
			t.Fatalf("draws %v output %v kept %v prefix %v stats %+v floor %d err %v", tc.draws, out, p.kept, e.prefix, stats, e.rewindFloor, err)
		}
	}
}

func TestVerifyBranchFailure(t *testing.T) {
	for _, fail := range []string{"verify", "cancel", "draw", "compact"} {
		e, base := scripted(t, 3)
		p := &branchedPredictor{scriptedPredictor: base, failKeep: fail == "compact"}
		e.run, e.draftTree, e.prefix = p, true, make([]int, 64)
		ctx, cancel := context.WithCancel(context.Background())
		base.fail = fail == "verify"
		if fail == "cancel" {
			base.stop = cancel
		}
		_, err := e.speculate(ctx, '!', 4, func([]float32) int {
			if fail == "draw" {
				return -1
			}
			return 'b'
		}, new(Speculation))
		cancel()
		if err == nil || len(e.prefix) != 64 || len(base.committed) != 0 || p.kept != nil {
			t.Fatalf("%s committed a branch, err %v", fail, err)
		}
	}
}

func TestVerifyBranchEnd(t *testing.T) {
	e, base := scripted(t, 3)
	p := &branchedPredictor{scriptedPredictor: base}
	e.run, e.draftTree, e.prefix = p, true, make([]int, 64)
	base.committed = slices.Clone(e.prefix)
	e.cfg.EOS = 'b'
	var stats Speculation
	out, err := e.speculate(context.Background(), '!', 4, func([]float32) int { return 'b' }, &stats)
	if err != nil || !slices.Equal(out, []int{'b'}) || !slices.Equal(p.kept, []uint8{0}) ||
		!slices.Equal(e.prefix[64:], []int{'!'}) || !slices.Equal(base.committed, e.prefix) || stats.Accepted != 1 {
		t.Fatalf("output %v kept %v prefix %v stats %+v err %v", out, p.kept, e.prefix, stats, err)
	}
}

// Exercise the actual checkpoint with task test-model DRAFT_TREE=1.
// The windowed layers wrap during verification at the default context.
func checkTreeLogits(t *testing.T, e *Engine) {
	t.Helper()
	ctx := context.Background()
	pos := min(e.slots-3, e.limit-e.draftTokens-1)
	if pos < 64 {
		t.Log("context too short for a full draft tree")
		return
	}
	code := strings.Repeat("func sum(x, y int) int { return x + y }\n", pos/4+1)
	prompt, err := e.encode(Request{Messages: []Message{{Role: "user", Text: code + "Review this code and explain what to fix."}}})
	if err != nil || len(prompt) < pos {
		t.Fatalf("tree test prompt %d tokens, err %v", len(prompt), err)
	}
	e.resetPrefix()
	base := prompt[len(prompt)-pos:]
	logits, err := e.advance(ctx, base, true)
	if err != nil {
		t.Fatal(err)
	}
	tree := e.run.(treePredictor)
	first := sample(logits, 0, nil)
	ids, parents, scores, err := tree.VerifyTree(ctx, first, pos, e.draftTokens)
	if err != nil {
		t.Fatal(err)
	}
	// Verification reuses the same output buffer. Rebuild every path
	// at the original position so siblings cannot affect one another.
	all := slices.Clone(scores)
	width := e.cfg.Vocab
	rows := func(i int) []uint8 {
		var path []uint8
		for j := i; ; j = int(parents[j]) {
			path = append(path, uint8(j))
			if j == 0 {
				break
			}
		}
		slices.Reverse(path)
		return path
	}
	// Continue from a leaf that skips siblings. The last independent
	// chain below restores this same history without any row moves.
	last := rows(len(ids) - 1)
	nextPos := pos + len(last)
	n := min(e.draftTokens, e.limit-nextPos-1)
	anchor := sample(all[len(all)-width:], 0, nil)
	var nextIDs []int
	var nextParents []uint8
	var nextScores []float32
	if len(last) < len(ids) && n > 0 {
		if err := tree.KeepPath(pos, last); err != nil {
			t.Fatal(err)
		}
		nextIDs, nextParents, nextScores, err = tree.VerifyTree(ctx, anchor, nextPos, n)
		if err != nil {
			t.Fatal(err)
		}
		nextScores = slices.Clone(nextScores)
	}
	for i := range ids {
		var path []int
		for _, row := range rows(i) {
			path = append(path, ids[row])
		}
		chain, err := e.run.(predictor).Verify(ctx, path, pos)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(all[i*width:(i+1)*width], chain[len(chain)-width:]) {
			t.Fatalf("tree row %d differs from its chain %v", i, path)
		}
	}
	t.Logf("all %d tree logits match individual paths at position %d", len(scores), pos)
	if nextScores != nil {
		tokens, parents, scores, err := tree.VerifyTree(ctx, anchor, nextPos, n)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(tokens, nextIDs) || !slices.Equal(parents, nextParents) || !slices.Equal(scores, nextScores) {
			t.Fatalf("continuation after compacting rows %v differs from replay", last)
		}
		t.Logf("draft and all %d continuation logits match after compacting rows %v", len(scores), last)
	}
	// Overwrite both target and assistant windows with a long reply.
	// A retry must predict the very same tree without a second prefill.
	length := e.slots - e.window + 32
	if e.slots < e.limit && length > 0 && length <= len(prompt) && pos+length <= e.limit {
		if _, err := e.advance(ctx, prompt[:length], false); err != nil {
			t.Fatal(err)
		}
		if reused, err := e.resume(ctx, base, nil); err != nil || reused != pos {
			t.Fatalf("reused %d/%d tokens after eviction, err %v", reused, pos, err)
		}
		tokens, branch, retry, err := tree.VerifyTree(ctx, first, pos, e.draftTokens)
		if err != nil || !slices.Equal(ids, tokens) || !slices.Equal(parents, branch) || !slices.Equal(all, retry) {
			t.Fatalf("tree changed on retry after %d tokens, err %v", length, err)
		}
		t.Logf("reused %d tokens after %d new rows, all draft tokens and target logits match", pos, length)
	}
}

func TestSpeculativeSampling(t *testing.T) {
	for _, width := range []int{1, 3, 15} {
		e, p := scripted(t, width)
		for _, temp := range []float64{0, 0.6} {
			p.random = temp > 0
			for _, wrong := range []int{-1, 0, 2} {
				p.wrong = wrong
				for _, n := range []int{1, 2, 3, 5, 23} {
					e.resetPrefix()
					req := Request{Prompt: "X", MaxTokens: n, Temperature: temp, Seed: 37}
					text, end, err := collect(e, req)
					if err != nil {
						t.Fatal(err)
					}
					rng := rand.New(rand.NewPCG(37, 38))
					var want strings.Builder
					for i := range n {
						want.WriteString(e.tok.Piece(sample(p.logits(i), temp, rng)))
					}
					if text != want.String() || end.OutputTokens != n || end.Finish != MaxTokens || len(e.prefix) != n || !slices.Equal(p.committed, e.prefix) {
						t.Fatalf("width=%d temp=%v wrong=%d got %q want %q end=%+v prefix=%v", width, temp, wrong, text, want.String(), end, e.prefix)
					}
					s := end.Speculation
					if (s.Verifications == 0) != (n < 3) || s.Accepted > s.Proposed || wrong == 0 && s.Accepted != 0 || wrong == -1 && temp == 0 && s.Proposed != s.Accepted {
						t.Fatalf("unexpected speculation counts %+v", s)
					}
				}
			}
		}
	}
}

func TestDraftDecodeProbe(t *testing.T) {
	for _, width := range []int{1, 3, 6, 7, 11} {
		e, p := scripted(t, width)
		prompt := []int{1, 2, 3}
		for _, wrong := range []int{-1, 0, 2} {
			p.wrong = wrong
			for _, steps := range []int{2, 7, 96} {
				// The fixed-length benchmark must ignore EOS even in a
				// verified block. The last reported prediction is unmasked.
				for _, eos := range []int{-1, 3, len(prompt) + steps - 1} {
					p.eosAt = eos
					first, _ := p.Forward(context.Background(), prompt, 0)
					generated := make([]int, steps)
					_, last, final := timeDraftDecode(t, e, prompt, first, steps, generated)
					want := append([]int{}, prompt...)
					for i := range steps {
						logits := p.logits(len(prompt) - 1 + i)
						logits[e.cfg.EOS] = float32(math.Inf(-1))
						want = append(want, sample(logits, 0, nil))
					}
					if !slices.Equal(generated, want[len(prompt):]) || !slices.Equal(final, p.logits(len(want)-1)) {
						t.Fatalf("draft trace differs from committed path at width=%d wrong=%d eos=%d steps=%d", width, wrong, eos, steps)
					}
					if !slices.Equal(p.committed, want) || last != sample(p.logits(len(want)-1), 0, nil) {
						t.Fatalf("width=%d wrong=%d eos=%d steps=%d, committed %v, last %d", width, wrong, eos, steps, p.committed, last)
					}
				}
			}
		}
	}
}

func TestSpeculativeStopAndRetry(t *testing.T) {
	e, p := scripted(t, 7)
	req := Request{Prompt: "X", MaxTokens: 17, Stop: []string{"bc"}}
	text, end, err := collect(e, req)
	if err != nil || text != "a" || end.Finish != StopSequence || end.OutputTokens != 3 || end.Stop != "bc" {
		t.Fatal(text, end, err)
	}
	if e.reuseLimit != 3 {
		t.Fatalf("unconsumed rows left reusable through %d", e.reuseLimit)
	}
	// A retry at the original prompt must sample its saved logits.
	req.Stop = nil
	p.eosAt = 4
	text, end, err = collect(e, req)
	if err != nil || text != "abcd" || end.Finish != EndTurn || end.OutputTokens != 5 || end.CachedTokens != 1 || end.Speculation.Accepted != 4 {
		t.Fatal(text, end, err)
	}
	p.eosAt = -1
	e.limit = 6
	text, end, err = collect(e, req)
	if err != nil || text != "abcde" || end.Finish != ContextLimit || end.OutputTokens != 5 || end.Speculation.Proposed != 3 {
		t.Fatal(text, end, err)
	}
	for chunk, err := range e.Generate(context.Background(), req) {
		if err != nil {
			t.Fatal(err)
		}
		if chunk.Text == "b" {
			break
		}
	}
	if e.reuseLimit != 2 {
		t.Fatalf("early exit left future rows reusable through %d", e.reuseLimit)
	}
}

func TestSpeculativeCancel(t *testing.T) {
	e, p := scripted(t, 3)
	for _, fail := range []bool{false, true} {
		ctx, cancel := context.WithCancel(context.Background())
		p.stop, p.fail = cancel, fail
		var last error
		for _, err := range e.Generate(ctx, Request{Prompt: "X", MaxTokens: 10}) {
			last = err
		}
		cancel()
		if last == nil || !fail && !errors.Is(last, context.Canceled) || len(e.prefix) > 0 {
			t.Fatal(last, e.prefix)
		}
	}
}

func TestMTPWidths(t *testing.T) {
	qwen, err := readConfig(qFixture(t))
	if err != nil {
		t.Fatal(err)
	}
	ink, err := readConfig(inklingFixture(t))
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		model              config
		limit, metal, cuda int
	}{
		{qwen, 3, 1, 1},
		{config{M5: &mistral.Config{}}, 1, 1, 1},
		{ink, 7, 3, 1},
	} {
		for backend, def := range map[string]int{"metal": tc.metal, "cuda": tc.cuda} {
			for n := -1; n <= tc.limit+1; n++ {
				got, err := draftLength(tc.model, Options{MTP: true, Backend: backend, DraftTokens: n})
				want := n
				if n == 0 {
					want = def
				}
				if (err != nil) != (n < 0 || n > tc.limit) || err == nil && got != want {
					t.Fatalf("%s %s width %d returned %d, %v", tc.model.Type, backend, n, got, err)
				}
			}
		}
	}
}

func TestDraftOptions(t *testing.T) {
	e := fixture(t, Options{})
	for _, opt := range []Options{
		{MTP: true}, {Backend: "cpu", MTP: true}, {Backend: "metal", MTP: true, DFlash2: "other"},
		{Backend: "cuda", MTP: true, DraftTokens: 4}, {Backend: "cuda", DFlash2: "assistant"}, {DraftTokens: 1},
	} {
		if _, err := draftLength(e.cfg, opt); err == nil {
			t.Fatalf("invalid options accepted %+v", opt)
		}
	}
	c, err := readConfig(museFixture(t))
	if err != nil {
		t.Fatal(err)
	}
	for backend, def := range map[string]int{"metal": 7, "cuda": 3} {
		for _, n := range []int{-1, 0, 1, 3, 7, 15, 16} {
			got, err := draftLength(c, Options{Backend: backend, DFlash2: "assistant", DraftTokens: n})
			if (err != nil) != (n < 0 || n > 15) || n == 0 && got != def || err == nil && n > 0 && got != n {
				t.Fatal(backend, n, got, err)
			}
		}
	}
	c.Dim, c.Heads, c.KVHeads = 128, 32, 2
	for _, backend := range []string{"metal", "cuda"} {
		for _, nvfp4 := range []bool{false, true} {
			c.Muse.NVFP4 = nvfp4
			for _, bits := range []int{4, 8, 32} {
				tree := Options{Backend: backend, DFlash2: "assistant", DraftTree: true, KVBits: bits}
				if got, err := draftLength(c, tree); err != nil || got != 7 {
					t.Fatalf("%s tree NVFP4=%t KV%d returned %d, %v", backend, nvfp4, bits, got, err)
				}
				tree.DraftTokens = 11
				if got, err := draftLength(c, tree); err != nil || got != 11 {
					t.Fatalf("%s tree override NVFP4=%t KV%d returned %d, %v", backend, nvfp4, bits, got, err)
				}
			}
		}
	}
	for _, invalid := range []Options{
		{Backend: "cpu", DFlash2: "assistant", DraftTree: true},
		{Backend: "cuda", DraftTree: true},
		{Backend: "cuda", DFlash2: "assistant", DraftTree: true, DraftTokens: 16},
	} {
		if _, err := draftLength(c, invalid); err == nil {
			t.Fatalf("accepted invalid tree options %+v", invalid)
		}
	}
	dir, other := nvFixture(t), t.TempDir()
	if err := testmodel.Assistant(other, false); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(dir, Options{Backend: "cuda", DFlash2: other}); err == nil || !strings.Contains(err.Error(), "NVFP4") {
		t.Fatal(err)
	}
}

func TestAssistantCompatibility(t *testing.T) {
	target, assistant := museFixture(t), t.TempDir()
	if err := testmodel.Assistant(assistant, false); err != nil {
		t.Fatal(err)
	}
	c, err := readConfig(target)
	if err != nil {
		t.Fatal(err)
	}
	snap, err := checkpoint.Open(target)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(assistant, "config.json")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.Muse.PlanDFlash2(c.Config, snap, 128, assistant); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ batch, slots int }{
		{0, 519}, {128, 519}, {768, 775}, {1024, 1024},
	} {
		cfg := c.Config
		cfg.PromptBatch = tc.batch
		p, err := c.Muse.PlanDFlash2(cfg, snap, 1024, assistant)
		if err != nil {
			t.Fatal(err)
		}
		if p.Slots != tc.slots {
			t.Fatalf("batch=%d target slots=%d want %d", tc.batch, p.Slots, tc.slots)
		}
		for _, step := range p.Draft.Steps {
			if (step.Kind == "score" || step.Kind == "mix") && step.Slots != tc.slots {
				t.Fatalf("batch=%d assistant %s slots=%d want %d", tc.batch, step.Kind, step.Slots, tc.slots)
			}
		}
	}
	for _, tc := range []struct{ field, replacement string }{
		{`"bits":4`, `"bits":8`},
		{`"format":"packed"`, `"format":"other"`},
		{`"rope_type":"default"`, `"rope_type":"linear"`},
		{`"max_position_embeddings":1024`, `"max_position_embeddings":64`},
		{`"mask_token_id":260,`, ""},
		{`"target_layer_ids":[0,1]`, `"target_layer_ids":[1,1]`},
		{`"target_layer_ids":[0,1]`, `"target_layer_ids":[0,2]`},
		{`"selector_top_k":16`, `"selector_top_k":32`},
		{`"conv_group_size":16`, `"conv_group_size":8`},
		{`"block_size":16`, `"block_size":32`},
	} {
		bad := strings.Replace(string(data), tc.field, tc.replacement, 1)
		if bad == string(data) {
			t.Fatalf("test fixture missing %s", tc.field)
		}
		if err := os.WriteFile(path, []byte(bad), 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := c.Muse.PlanDFlash2(c.Config, snap, 128, assistant); err == nil {
			t.Errorf("accepted incompatible assistant after replacing %s with %s", tc.field, tc.replacement)
		}
	}
}

// Run the actual predictor programs and compare each committed target logit
// to ordinary single-token execution. A second engine holds the serial state.
func checkPredictors(t *testing.T, backend string) {
	t.Helper()
	// The three-token selector path also covers the anchor token,
	// candidate ordering and conditioning on the previous winner.
	for _, tc := range []struct {
		name      string
		fp32, kv4 []int
	}{
		{"mtp", []int{45}, []int{45}},
		// The tiny Inkling vocabulary includes the tool invocation at ID 269.
		{"dspark", []int{133, 269, 82}, []int{233, 264, 52}},
		{"mistral", []int{60}, []int{225}},
		{"mistral-int8", []int{60}, []int{60}},
		{"int4", []int{238, 26, 248}, []int{238, 270, 248}},
		{"nvfp4", []int{68, 148, 77}, []int{148, 148, 77}},
	} {
		kind := tc.name
		t.Run(kind, func(t *testing.T) {
			isMistral := kind == "mistral" || kind == "mistral-int8"
			one := kind == "mtp" || isMistral
			var c config
			var snap *checkpoint.Snapshot
			var err error
			dir, assistant := t.TempDir(), t.TempDir()
			if isMistral {
				c.Config = testgraph.Mistral(t, false).Config
			} else {
				switch kind {
				case "dspark":
					err = testmodel.Inkling(dir)
				case "mtp":
					err = testmodel.MTP(dir)
				case "int4":
					err = testmodel.Muse(dir)
				case "nvfp4":
					err = testmodel.MuseNVFP4(dir)
				}
				if err == nil && !one && kind != "dspark" {
					err = testmodel.Assistant(assistant, kind == "nvfp4")
				}
				if err != nil {
					t.Fatal(err)
				}
				c, err = readConfig(dir)
				if err != nil {
					t.Fatal(err)
				}
				snap, err = checkpoint.Open(dir)
				if err != nil {
					t.Fatal(err)
				}
			}

			for _, bits := range []int{32, 4} {
				opt := Options{Backend: backend, Bits: 4, Context: 512, KVBits: bits}
				opt.GPUSampling = bits == 4 && (backend == "cuda" || backend == "metal")
				open := func(draft bool) graph.Executor {
					t.Helper()
					o := opt
					var plan *graph.Program
					var err error
					if isMistral {
						o.MTP = draft
						o.Bits = 0
						if kind == "mistral-int8" {
							o.Bits = 8
						}
						plan = testgraph.Mistral(t, draft)
					} else if !draft {
						plan, err = planModel(c, snap, o.Context)
					} else if kind == "dspark" {
						o.MTP = true
						plan, err = c.Ink.PlanMTP(c.Config, snap, o.Context, dir)
					} else if one {
						o.MTP = true
						plan, err = c.Q4.PlanMTP(c.Config, snap, o.Context)
					} else {
						o.DFlash2 = assistant
						plan, err = c.Muse.PlanDFlash2(c.Config, snap, o.Context, assistant)
					}
					if err == nil {
						err = plan.PackKV(bits)
					}
					if err != nil {
						t.Fatal(err)
					}
					device, err := newGPU(plan, o)
					if err != nil {
						t.Fatal(err)
					}
					t.Cleanup(device.Close)
					return device
				}
				serial, device := open(false), open(true)
				draft := device.(predictor)
				ctx := context.Background()
				run := func(r graph.Executor, ids []int, pos int) []float32 {
					t.Helper()
					logits, err := r.Forward(ctx, ids, pos)
					if err != nil {
						t.Fatal(err)
					}
					return logits
				}
				check := func(pos int, a, b []float32) {
					t.Helper()
					if len(a) != len(b) {
						t.Fatal(len(a), len(b))
					}
					for j, v := range a {
						if !(math.Abs(float64(v-b[j])) < 1e-4) {
							t.Fatalf("KV%d at pos=%d id=%d got %v want %v", bits, pos, j, v, b[j])
						}
					}
				}
				prefix := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
				check(0, run(device, prefix, 0), run(serial, prefix, 0))
				for _, r := range []graph.Executor{serial, device} {
					if err := r.Checkpoint(true); err != nil {
						t.Fatal(err)
					}
				}
				for i, width := range []int{3, 1, 2, 7, 15, 4} {
					if kind == "dspark" {
						width = min(7, width)
					}
					if isMistral {
						width = 1
					}
					if kind == "mtp" {
						width = []int{1, 2, 3, 3, 2, 3}[i]
					}
					pos, token := len(prefix), 65+i
					guesses, err := draft.Propose(ctx, prefix, token, width)
					if err != nil || len(guesses) != width {
						t.Fatal(guesses, err)
					}
					if i == 0 {
						want := tc.fp32
						if bits == 4 {
							want = tc.kv4
						}
						if !slices.Equal(want, guesses) {
							t.Fatalf("KV%d proposals %v want %v", bits, guesses, want)
						}
					}
					if i == 1 {
						var buf bytes.Buffer
						if err := device.SaveHistory(ctx, &buf, pos, true); err != nil {
							t.Fatal(err)
						}
						// Exercise target taps, draft caches, pooled keys and the
						// cursor after a different session has used the predictor.
						withOtherSession(t, device, func() {
							other := slices.Clone(prefix)
							slices.Reverse(other)
							run(device, other, 0)
							if _, err := draft.Propose(ctx, other, 42, width); err != nil {
								t.Fatal(err)
							}
							if err := device.LoadHistory(ctx, &buf, prefix, true); err != nil {
								t.Fatal(err)
							}
							if fresh, err := draft.Propose(ctx, prefix, token, width); err != nil || !slices.Equal(fresh, guesses) {
								t.Fatalf("KV%d rebuilt proposals %v want %v: %v", bits, fresh, guesses, err)
							}
						})
						again, err := draft.Propose(ctx, prefix, token, width)
						if err != nil || !slices.Equal(again, guesses) {
							t.Fatalf("KV%d switched proposals %v want %v: %v", bits, again, guesses, err)
						}
					}
					for _, id := range guesses {
						if id < 0 || id >= c.Vocab {
							t.Fatal(id)
						}
					}
					ids := append([]int{token}, guesses...)
					scores, err := draft.Verify(ctx, ids, pos)
					if err != nil {
						t.Fatal(err)
					}
					used := []int{1, 2, 1, len(ids), 2, 1}[i]
					if err = draft.Commit(used, len(ids)); err != nil {
						t.Fatal(err)
					}
					for j, id := range ids[:used] {
						check(pos+j, scores[j*c.Vocab:(j+1)*c.Vocab], run(serial, []int{id}, pos+j))
					}
					prefix = append(prefix, ids[:used]...)
				}
				for _, r := range []graph.Executor{serial, device} {
					if err := r.Checkpoint(false); err != nil {
						t.Fatal(err)
					}
				}
				// The predictor has advanced past a partial index group.
				// A prompt retry must recover the original first proposal.
				want := tc.fp32
				if bits == 4 {
					want = tc.kv4
				}
				again, err := draft.Propose(ctx, prefix[:11], 65, len(want))
				if err != nil || !slices.Equal(again, want) {
					t.Fatalf("KV%d retry got %v want %v: %v", bits, again, want, err)
				}
				check(11, run(device, []int{48}, 11), run(serial, []int{48}, 11))
			}
		})
	}
}

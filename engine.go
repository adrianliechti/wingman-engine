// Package engine runs a local Hugging Face checkpoint. Generate is synchronous,
// lazy and cancelable. An engine can schedule independent conversations
// over the same weights and workspace.
package engine

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"unicode/utf8"

	"github.com/adrianliechti/wingman-engine/internal/chatterbox"
	"github.com/adrianliechti/wingman-engine/internal/checkpoint"
	"github.com/adrianliechti/wingman-engine/internal/gpu"
	"github.com/adrianliechti/wingman-engine/internal/graph"
	"github.com/adrianliechti/wingman-engine/internal/jina"
	"github.com/adrianliechti/wingman-engine/internal/tokenizer"
	"github.com/adrianliechti/wingman-engine/internal/vision"
	"github.com/adrianliechti/wingman-engine/internal/whisper"
	"github.com/adrianliechti/wingman-engine/pkg/model"
	"github.com/adrianliechti/wingman-engine/pkg/model/gemma"
	"github.com/adrianliechti/wingman-engine/pkg/model/inkling"
	"github.com/adrianliechti/wingman-engine/pkg/model/mistral"
	"github.com/adrianliechti/wingman-engine/pkg/model/muse"
	"github.com/adrianliechti/wingman-engine/pkg/model/qwen"
)

type Options struct {
	MTP                bool   // built-in predictor for Qwen4, Mistral 5 or Inkling
	GPUSampling        bool   // sample decode tokens on CUDA or Metal when supported
	CUDAGraphs         bool   // capture and replay single-token target decoding on CUDA
	DFlash2            string // directory containing the paired Muse assistant
	DraftTree          bool   // verify alternative DFlash-2 branches on CUDA or Metal
	DraftTokens        int    // maximum speculative tokens per verification, 0 for model default
	PagedKV            bool   // commit linear KV memory in pages as the prefix grows
	SharedPrefix       bool   // allow prompt reuse across keys in a trusted engine
	KVBits             int    // 0/32 for FP32, 8 or 4 for grouped signed integer KV
	Backend            string // cpu (default), metal or cuda
	Bits               int    // 0 keeps source precision, 4/8 pack Qwen4 or Gemma 4, 8 packs Mistral dense weights
	ExpertBits         int    // Qwen4 or Gemma 4 routed experts only, 0 inherits Bits
	ExpertGroupSize    int    // Qwen4 or Gemma 4 INT4 routed experts only, 0/32 for standard or 64 to save memory
	ExpertCacheBytes   int64  // GPU budget for Qwen4 or Gemma 4 routed experts, zero keeps all resident
	CacheDir           string // packed weights, defaults to WeightsDir(), "-" disables disk caching
	Parallel           int    // maximum active generations sharing the executor, 0/1 runs serially
	PrefillQuantum     int    // maximum text tokens per scheduler turn, zero adapts to load
	SessionCacheBytes  int64  // extra memory for idle generation sessions, zero keeps only the active session
	SessionDiskBytes   int64  // maximum on-disk prompt history, zero disables persistence
	SessionCacheDir    string // defaults to WINGMAN_HOME/cache/sessions when persistence is enabled
	Checkpoints        int    // prompt boundaries retained per session, defaults to one
	CheckpointInterval int    // optional token interval for additional checkpoints during text prefill
	Context            int    // defaults to min(4096, model limit), full limit for embedding and ranking, fixed for speech
}

type Message = model.Message
type Part = model.Part
type Tool = model.Tool
type ToolCall = model.ToolCall

type Request struct {
	Cache           CacheControl
	Prompt          string // raw completion, mutually exclusive with Messages
	Messages        []Message
	Tools           []Tool         // functions available in this chat
	JSONSchema      map[string]any // constrain the response to a JSON Schema, {} accepts any JSON value
	RequireTool     bool           // return exactly one schema-constrained function call
	StrictTools     bool           // constrain function calls while allowing a direct answer
	MaxTokens       int            // zero defaults to 256, or 1024 for Mistral and high-effort Inkling
	Stop            []string
	Temperature     float64 // zero for greedy decoding
	TopK            int     // zero leaves the vocabulary unrestricted
	TopP            float64 // zero or one disables nucleus sampling
	MinP            float64 // minimum probability relative to the best token
	PresencePenalty float64 // subtract once per distinct token already generated
	ModelSampling   bool    // use the checkpoint's recommended sampling settings
	Seed            uint64
	Thinking        bool   // request higher reasoning effort for chat
	ReasoningEffort string // off, minimal, low, medium, high, xhigh or max
}

type Finish string

const (
	EndTurn      Finish = "end_turn"
	MaxTokens    Finish = "max_tokens"
	ContextLimit Finish = "context_exceeded"
	StopSequence Finish = "stop_sequence"
)

type Chunk struct {
	ToolCall                                *ToolCall // a complete native invocation, without executing it
	Speculation                             Speculation
	Text                                    string
	Finish                                  Finish
	Stop                                    string
	InputTokens, OutputTokens, CachedTokens int
	CacheWriteTokens                        int
	SharedTokens                            int   // prompt tokens reused from another key, included in CachedTokens
	SharedKVBytes                           int64 // CUDA pages shared with the source when this request started
	BatchedTokens                           int   // decode steps executed together with other sessions
	CUDAGraphReplays                        int   // launches that reused a captured target decode
	SessionBytes                            int64 // history bytes when the session cache or parallel generation is enabled
	DiskReadBytes, DiskWriteBytes           int64 // successfully restored or persisted prompt snapshots
}

// ErrInvalidRequest identifies input that the selected model cannot accept.
var ErrInvalidRequest = model.ErrInvalidRequest

// ErrSourceWeights indicates that the model requires Options.Bits to be zero.
var ErrSourceWeights = errors.New("model requires source weights (bits=0)")

type Engine struct {
	session
	sessions      sessionCache
	sharedPrefix  bool
	disk          *sessionDisk
	checkpoints   int
	interval      int
	speech        *chatterbox.Model
	transcriber   *whisper.Model
	encoder       *jina.Model
	vision        *vision.Encoder
	visionErr     error
	cfg           config
	tok           *tokenizer.BPE
	languageOnce  sync.Once
	language      []grammarToken
	limit         int
	slot          chan struct{}
	scheduler     *scheduler
	stats         statistics
	run           graph.Executor
	experts       *gpu.ExpertCounters
	draftTokens   int
	draftTree     bool
	gpuSampling   bool
	window, slots int
}

func (c config) loadTokenizer(dir string) (*tokenizer.BPE, error) {
	var err error
	tokPath := filepath.Join(dir, "tokenizer.json")
	if _, err := os.Stat(tokPath); os.IsNotExist(err) {
		tokPath = filepath.Join(dir, "tokenizer-compat", "tokenizer.json")
	}
	var tok *tokenizer.BPE
	if c.Gemma != nil {
		tok, err = tokenizer.LoadGemma(tokPath, c.Vocab+c.Gemma.Markers)
		if err == nil {
			err = gemma.Configure(tok, c.Gemma.BOS, c.EOS)
		}
		if err == nil && c.Jina == jina.Decision {
			err = jina.CheckMarkers(tok, c.Vocab)
		}
	} else if c.M5 != nil {
		tok, err = mistral.Load(filepath.Join(dir, "tekken.json"), c.Vocab)
	} else {
		tok, err = tokenizer.Load(tokPath, c.Vocab)
	}
	if err != nil {
		return nil, err
	}
	if c.Ink != nil {
		if err = inkling.Configure(tok, c.EOS); err != nil {
			return nil, err
		}
	}
	if c.Muse != nil {
		if err = muse.Configure(tok, c.Muse.BOS, c.EOS); err != nil {
			return nil, err
		}
	}
	return tok, nil
}

func validateExperts(opts Options, hasExperts bool) error {
	if opts.ExpertBits != 0 && (!hasExperts || opts.ExpertBits != 4 && opts.ExpertBits != 8) {
		return errors.New("expert bits must be 4 or 8 and require Qwen4 or Gemma 4 MoE")
	}
	if n := opts.ExpertGroupSize; n != 0 {
		bits := opts.ExpertBits
		if bits == 0 {
			bits = opts.Bits
		}
		if !hasExperts || bits != 4 || (n != 32 && n != 64) {
			return errors.New("expert group size must be 32 or 64 and requires Qwen4 or Gemma 4 INT4 routed experts")
		}
	}
	return nil
}

// Open loads a local snapshot by name or explicit path. See ModelPath.
func Open(dir string, opts Options) (*Engine, error) {
	if opts.Parallel < 0 {
		return nil, errors.New("parallel generation count must be non-negative")
	}
	if opts.ExpertCacheBytes < 0 || opts.ExpertCacheBytes > 0 && opts.Backend != "cuda" && opts.Backend != "metal" {
		return nil, errors.New("expert cache size must be non-negative and offloading requires CUDA or Metal")
	}
	if opts.PrefillQuantum < 0 || opts.PrefillQuantum > 0 && opts.Parallel <= 1 {
		return nil, errors.New("a prefill quantum must be positive and requires parallel generation")
	}
	if opts.CUDAGraphs && opts.Backend != "cuda" {
		return nil, errors.New("CUDA graphs require a CUDA backend")
	}
	if opts.GPUSampling && opts.Backend != "cuda" && opts.Backend != "metal" {
		return nil, errors.New("GPU sampling requires a CUDA or Metal backend")
	}
	if opts.SessionCacheBytes < 0 || opts.SessionDiskBytes < 0 {
		return nil, errors.New("session cache size must be non-negative")
	}
	if opts.SharedPrefix && opts.SessionCacheBytes == 0 {
		return nil, errors.New("shared prefix reuse requires a positive session cache budget")
	}
	if opts.SessionCacheDir != "" && opts.SessionDiskBytes == 0 {
		return nil, errors.New("session cache directory requires a positive session disk budget")
	}
	if opts.Checkpoints < 0 || opts.CheckpointInterval < 0 || opts.CheckpointInterval > 0 && opts.Checkpoints < 2 {
		return nil, errors.New("checkpoint count and interval must be non-negative and an interval requires at least two checkpoints")
	}
	if opts.Bits != 0 && opts.Bits != 4 && opts.Bits != 8 {
		return nil, errors.New("bits must be 0, 4 or 8")
	}
	dir, err := ModelPath(dir)
	if err != nil {
		return nil, err
	}
	if opts.DFlash2 != "" {
		opts.DFlash2, err = ModelPath(opts.DFlash2)
		if err != nil {
			return nil, err
		}
	}
	c, err := readConfig(dir)
	if err != nil {
		return nil, err
	}
	if opts.Parallel > 1 && (c.Jina != "" || c.Type == chatterbox.Architecture || c.Type == whisper.Architecture) {
		return nil, errors.New("parallel generation requires a text generation model")
	}
	hasExperts := c.Q4 != nil || c.Gemma != nil && c.Gemma.MoE
	if opts.ExpertCacheBytes > 0 && !hasExperts {
		return nil, errors.New("expert offloading requires Qwen4 or Gemma 4 MoE")
	}
	if c.Jina == jina.Omni || c.Jina == jina.Ranking {
		return openJina(dir, c, opts)
	}
	if c.Type == chatterbox.Architecture || c.Type == whisper.Architecture {
		return openAudio(dir, c, opts)
	}
	if err = c.validate(); err != nil {
		return nil, err
	}
	if c.modelOpt() {
		if opts.Bits == 8 || opts.ExpertBits != 0 || opts.ExpertGroupSize != 0 {
			return nil, errors.New("ModelOpt NVFP4 uses its shipped mixed precision, use bits 0 or 4 without expert overrides")
		}
		opts.Bits = 0
	}
	snap, err := checkpoint.Open(dir)
	if err != nil {
		return nil, err
	}
	if snap.Package != nil {
		if c.Jina != "" || c.modelOpt() {
			return nil, errors.New("unsupported Wingman package architecture")
		}
		if err := usePackage(&opts, snap.Package); err != nil {
			return nil, err
		}
	}
	if err := validateExperts(opts, hasExperts); err != nil {
		return nil, err
	}
	if c.Ink != nil && opts.Bits == 8 {
		return nil, errors.New("Inkling already has NVFP4 and MXFP8 experts, use bits 4 or 0")
	}
	if c.Muse != nil && opts.Bits == 8 {
		return nil, errors.New("Muse is already packed, use bits 4 or 0")
	}
	// A 4-bit request for a checkpoint with native 4-bit tensors
	// keeps the rest of its shipped mixed precision intact.
	if opts.Bits == 4 && (c.Ink != nil || c.Muse != nil || c.M5 != nil) {
		opts.Bits = 0
	}
	if opts.Context == 0 {
		opts.Context = min(c.MaxLen, 4096)
	}
	if opts.Context < 2 || opts.Context > c.MaxLen {
		return nil, fmt.Errorf("context must be between 2 and %d", c.MaxLen)
	}
	if snap.Package == nil && (opts.Bits != 0 || opts.ExpertBits != 0) && opts.CacheDir == "" {
		opts.CacheDir, err = WeightsDir()
		if err != nil {
			return nil, err
		}
	}
	if opts.CacheDir == "-" {
		opts.CacheDir = ""
	}
	drafts, err := draftLength(c, opts)
	if err != nil {
		return nil, err
	}
	opts.DraftTokens = drafts
	if c.Muse != nil && opts.Backend == "cuda" {
		// Both KV rings need space for a whole batch before the first read.
		c.PromptBatch, err = gpu.ConfiguredBatch("WINGMAN_CUDA_BATCH", muse.CUDABatch, muse.CUDABatch)
		if err != nil {
			return nil, err
		}
	}
	var program *graph.Program
	switch {
	case opts.MTP && c.Ink != nil:
		program, err = c.Ink.PlanMTP(c.Config, snap, opts.Context, dir)
	case opts.MTP && c.M5 != nil:
		program, err = c.M5.PlanMTP(c.Config, snap, opts.Context)
	case opts.MTP:
		program, err = c.Q4.PlanMTP(c.Config, snap, opts.Context)
	case opts.DFlash2 != "":
		program, err = c.Muse.PlanDFlash2(c.Config, snap, opts.Context, opts.DFlash2)
	default:
		program, err = planModel(c, snap, opts.Context)
	}
	if err != nil {
		return nil, err
	}
	if err = validateAssignments(program, snap); err != nil {
		return nil, err
	}
	if err = program.PackKV(opts.KVBits); err != nil {
		return nil, err
	}
	tok, err := c.loadTokenizer(dir)
	if err != nil {
		return nil, err
	}
	e := &Engine{cfg: c, draftTokens: drafts, draftTree: opts.DraftTree, tok: tok, window: program.Window, slots: program.Slots, limit: opts.Context, slot: make(chan struct{}, 1)}
	e.sessions.budget = opts.SessionCacheBytes
	e.sharedPrefix = opts.SharedPrefix
	e.gpuSampling = opts.GPUSampling
	e.checkpoints, e.interval = max(1, opts.Checkpoints), opts.CheckpointInterval
	if opts.SessionDiskBytes > 0 && c.Jina == "" {
		e.disk, err = openSessionDisk(dir, opts, snap.Package)
		if err != nil {
			return nil, fmt.Errorf("session disk cache: %w", err)
		}
	}
	if c.Jina == "" {
		e.vision, e.visionErr = vision.New(c.Type, c.Hidden, c.Vision, snap)
	}
	switch opts.Backend {
	case "", "cpu":
		e.run, err = newCPU(program, opts)
		if err != nil {
			return nil, err
		}
	case "metal", "cuda":
		e.run, err = newGPU(program, opts)
		if err != nil {
			return nil, err
		}
		if counter, ok := e.run.(interface{ ExpertCache() *gpu.ExpertCounters }); ok {
			e.experts = counter.ExpertCache()
		}
	default:
		return nil, fmt.Errorf("unknown backend %q", opts.Backend)
	}
	if opts.Parallel > 1 {
		e.scheduler = newScheduler(opts, e.run)
	}
	return e, nil
}

// ExpertCacheStats counts Qwen4 and Gemma 4 routed weights on a single GPU.
type ExpertCacheStats = gpu.ExpertCacheStats

// ExpertCacheStats returns allocation sizes and cumulative transfers across
// all sessions. It is safe to call during generation and after Close.
func (e *Engine) ExpertCacheStats() ExpertCacheStats { return e.experts.Snapshot() }

// Task returns the inference method supported by this checkpoint.
func (e *Engine) Task() string {
	switch e.cfg.Type {
	case chatterbox.Architecture:
		return "speech"
	case whisper.Architecture:
		return "transcribe"
	}
	switch e.cfg.Jina {
	case jina.Omni:
		return "embed"
	case jina.Ranking:
		return "rerank"
	case jina.Decision:
		return "decide"
	default:
		return "generate"
	}
}

func (e *Engine) accepts(ctx context.Context, task string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if e.Task() != task {
		return fmt.Errorf("%w: model supports %s, requested %s", ErrInvalidRequest, e.Task(), task)
	}
	return nil
}

func (e *Engine) acquire(ctx context.Context, task string) error {
	if err := e.accepts(ctx, task); err != nil {
		return err
	}
	select {
	case e.slot <- struct{}{}:
	case <-ctx.Done():
		return ctx.Err()
	}
	if err := ctx.Err(); err != nil {
		<-e.slot
		return err
	}
	if e.encoder == nil && e.run == nil && e.speech == nil && e.transcriber == nil {
		<-e.slot
		return errClosed
	}
	return nil
}

func (e *Engine) release() {
	<-e.slot
}

// StreamsThinking reports whether reasoning markers appear in the response.
// Gemma, Muse, Inkling and Mistral filter private blocks before streaming text.
func (e *Engine) StreamsThinking() bool { return e.cfg.Q4 != nil }

// Close waits for active requests. Call after leaving generation iterators.
func (e *Engine) Close() {
	if e.scheduler != nil {
		e.scheduler.shutdown()
	}
	e.slot <- struct{}{}
	defer func() { <-e.slot }()
	if e.speech != nil {
		e.speech.Close()
		e.speech = nil
	}
	if e.transcriber != nil {
		e.transcriber.Close()
		e.transcriber = nil
	}
	if e.encoder != nil {
		if e.encoder.Device != nil {
			e.encoder.Device.Close()
		}
		e.encoder = nil
	}
	if e.run != nil {
		if e.scheduler != nil {
			e.scheduler.hot = cachedSession{}
		}
		e.sessions.close()
		e.publishCache()
		e.run.Close()
		e.run = nil
		e.resetPrefix()
	}
}

func (e *Engine) encode(r Request) ([]int, error) {
	return e.encodePrompt(r, nil)
}

func (e *Engine) encodePrompt(r Request, media *mediaPrompt) ([]int, error) {
	if (r.Prompt == "") == (len(r.Messages) == 0) {
		return nil, errors.New("provide either a prompt or chat messages")
	}
	if !r.validSampling() {
		if r.ModelSampling {
			return nil, errors.New("choose either model sampling or manual sampling settings")
		}
		return nil, errors.New("invalid sampling settings")
	}
	if r.MaxTokens < 0 {
		return nil, errors.New("invalid generation settings")
	}
	switch r.ReasoningEffort {
	case "", "none", "off", "minimal", "low", "medium", "high", "xhigh", "max":
	default:
		return nil, fmt.Errorf("unsupported reasoning effort %q", r.ReasoningEffort)
	}
	for _, s := range r.Stop {
		if s == "" || !utf8.ValidString(s) {
			return nil, errors.New("invalid stop sequence")
		}
	}
	if r.Prompt != "" {
		if len(r.Tools) > 0 {
			return nil, errors.New("tools require chat messages")
		}
		if e.cfg.M5 != nil {
			return append([]int{e.tok.Added["<s>"]}, e.tok.Encode(r.Prompt)...), nil
		}
		// Base Gemma tokenizers prepend BOS. The instruction checkpoints
		// leave it to the chat template, even when encoding plain text.
		if e.cfg.Gemma != nil && !e.cfg.Gemma.Chat {
			return append([]int{e.cfg.Gemma.BOS}, e.tok.Encode(r.Prompt)...), nil
		}
		if e.cfg.Muse != nil {
			return append([]int{e.cfg.Muse.BOS}, e.tok.Encode(r.Prompt)...), nil
		}
		return e.tok.Encode(r.Prompt), nil
	}
	return e.chat(r.Messages, r.Tools, r.effort(), true, media)
}

func (r Request) effort() string {
	if r.JSONSchema != nil || r.RequireTool || r.StrictTools {
		return "off"
	}
	switch r.ReasoningEffort {
	case "":
		if r.Thinking {
			return "high"
		}
	case "off", "none":
	default:
		return r.ReasoningEffort
	}
	return "off"
}

// Use the same template for generation and explicit cache boundaries.
func (e *Engine) chat(messages []Message, tools []Tool, effort string, generation bool, media *mediaPrompt) ([]int, error) {
	var visuals []Part
	for _, m := range messages {
		if len(m.Parts) > 0 {
			if m.Text != "" || (m.Role != "user" && m.Role != "tool") {
				return nil, errors.New("parts require a user or tool message without Text")
			}
			for _, part := range m.Parts {
				if err := validatePart(part); err != nil {
					return nil, err
				}
				if part.Text == "" {
					visuals = append(visuals, part)
				}
			}
		}
		for _, c := range m.ToolCalls {
			if m.Role != "assistant" || !c.Valid() {
				return nil, errors.New("invalid assistant tool call")
			}
		}
	}
	render := qwen.ChatWithTools
	switch {
	case e.cfg.Gemma != nil:
		render = gemma.ChatWithTools
	case e.cfg.Ink != nil:
		render = inkling.ChatWithTools
	case e.cfg.Muse != nil:
		render = muse.ChatWithTools
	case e.cfg.M5 != nil:
		render = mistral.ChatWithTools
	}
	ids, err := render(e.tok, messages, tools, effort, generation)
	if err != nil || len(visuals) == 0 {
		return ids, err
	}
	return e.expandMedia(ids, visuals, media)
}

// Process native control tokens before joining UTF-8 fragments. A model
// can finish a call with its end token, but never with a budget cutoff.
type recipient interface {
	Push(piece string) (visible bool, call *ToolCall, err error)
}

func (e *Engine) recipient(r Request, thinking bool) recipient {
	if r.Prompt == "" {
		switch {
		case e.cfg.Gemma != nil:
			afterTool := len(r.Messages) > 0 && r.Messages[len(r.Messages)-1].Role == "tool"
			return &gemma.Recipient{Thinking: thinking && afterTool, Tools: len(r.Tools) > 0}
		case e.cfg.Ink != nil:
			return &inkling.Recipient{Tools: len(r.Tools) > 0}
		case e.cfg.Muse != nil:
			return muse.NewRecipient(thinking, r.Tools...)
		case e.cfg.M5 != nil:
			return &mistral.Recipient{Thinking: thinking, Tools: len(r.Tools) > 0}
		}
	}
	return nil
}

type preparedRequest struct {
	Request
	constraint *structured
	ids        []int
	mark       int
	media      mediaPrompt
	keys       []mediaKey
}

// Tokenizing a long prompt or hashing images must not hold up another
// stream, so this runs without the slot and only reads immutable state.
func (e *Engine) prepare(ctx context.Context, r Request) (*preparedRequest, error) {
	if err := e.accepts(ctx, "generate"); err != nil {
		return nil, err
	}
	p := &preparedRequest{Request: r}
	var err error
	p.constraint, err = e.constrain(&p.Request)
	if err == nil {
		p.ids, err = e.encodePrompt(p.Request, &p.media)
	}
	if err == nil && len(p.ids) >= e.limit {
		err = fmt.Errorf("prompt has %d tokens, context limit is %d", len(p.ids), e.limit)
	}
	if err == nil {
		p.mark, err = e.breakpoint(p.Request, p.ids)
	}
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrInvalidRequest, err)
	}
	p.keys, err = p.media.keys(ctx)
	return p, err
}

// Generate streams valid UTF-8 text followed by a terminal chunk with usage.
// Breaking the range immediately releases the slot, including during prefill
// errors. There is no producer goroutine to drain.
func (e *Engine) Generate(ctx context.Context, r Request) iter.Seq2[Chunk, error] {
	return e.generate(ctx, r, nil)
}

// Benchmarks observe the complete token stream before stop handling,
// special-token removal and filtering of private reasoning.
func (e *Engine) generate(ctx context.Context, request Request, onToken func(int)) iter.Seq2[Chunk, error] {
	return func(yield func(Chunk, error) bool) {
		measurement := e.stats.begin()
		reject := func(err error) {
			measurement.err = err
			measurement.finish()
			yield(Chunk{}, err)
		}
		var turn *generation
		if s := e.scheduler; s != nil {
			if err := s.admit(ctx, request.Cache.Key); err != nil {
				reject(err)
				return
			}
			defer s.leave(request.Cache.Key)
			turn = &generation{e: e}
		}
		defer measurement.finish()
		prompt, err := e.prepare(ctx, request)
		if err != nil {
			reject(err)
			return
		}
		if err := e.acquire(ctx, "generate"); err != nil {
			reject(err)
			return
		}
		defer e.release()
		measurement.admit()
		// Leave the active count before handing on the slot.
		defer measurement.finish()
		defer e.publishCache()
		if turn != nil {
			yield = turn.unlocked(yield)
		}
		fail := func(err error) {
			measurement.err = err
			yield(Chunk{}, err)
		}
		emit := func(c Chunk) bool {
			more := yield(c, nil)
			if !more {
				measurement.err = context.Canceled
			}
			return more
		}
		r, constraint, ids, mark, media := prompt.Request, prompt.constraint, prompt.ids, prompt.mark, prompt.media
		thinking := r.effort() != "off"
		maxTokens := r.MaxTokens
		if maxTokens == 0 {
			maxTokens = 256
			if e.cfg.M5 != nil || e.cfg.Ink != nil && thinking {
				maxTokens = 1024
			}
		}
		if turn != nil {
			if err := turn.start(r.Cache.Key); err != nil {
				fail(err)
				return
			}
			defer turn.finish()
		}
		e.beginSession(r.Cache.Key, mark)
		e.publishCache()
		defer e.endSession(r.Cache.TTL, mark)
		// An edit or a recycled session can leave a large unused suffix.
		// Trim once per request, never on an intermediate speculative row.
		if pager, ok := e.run.(interface{ TrimKV(int) }); ok {
			pager.TrimKV(len(ids))
		}
		shared, err := e.resume(ctx, ids[:mark], prompt.keys)
		var diskRead int64
		if err == nil && e.disk != nil {
			if mark == 0 {
				e.disk.drop(r.Cache.Key)
			} else if shared == 0 {
				diskRead, err = e.restoreDisk(ctx, ids[:mark])
				shared = len(e.prefix)
			}
		}
		var sharedTokens int
		var sharedBytes int64
		if err == nil && e.sharedPrefix && shared < mark {
			sharedTokens, sharedBytes, err = e.sharePrefix(ctx, ids[:mark])
			shared = len(e.prefix)
		}
		if err == nil {
			if pages, ok := e.run.(interface{ PrepareKV(int) error }); ok {
				err = pages.PrepareKV(shared)
			}
		}
		if err != nil {
			e.resetPrefix()
			fail(err)
			return
		}
		if len(media.spans) > 0 {
			clear, err := e.bindMedia(ctx, media, shared)
			if err != nil {
				e.resetPrefix()
				fail(err)
				return
			}
			defer clear()
		}
		e.reuseLimit = 0
		if r.Cache.Explicit {
			e.reuseLimit = mark
		}
		final := Chunk{
			InputTokens: len(ids), CachedTokens: shared, CacheWriteTokens: mark - shared,
			SharedTokens: sharedTokens, SharedKVBytes: sharedBytes, DiskReadBytes: diskRead, Finish: MaxTokens,
		}
		stats, _ := e.run.(interface{ GraphReplays() int })
		var before int
		if stats != nil {
			before = stats.GraphReplays()
		}
		scores, err := e.prefill(ctx, ids, mark, len(media.spans) == 0, r.Cache.TTL, &final, turn)
		if err != nil {
			e.resetPrefix()
			fail(err)
			return
		}
		measurement.prompt(final, e.session.bytes(e.run.Session()))
		budget := min(maxTokens, e.limit-len(ids))
		if budget < maxTokens {
			final.Finish = ContextLimit
		}
		draw, deviceDraw := e.decodingSampler(r, constraint)
		var input []int
		pending := ""
		recipient := e.recipient(r, thinking)
		var verified []int
		speculate := e.draftTokens > 0 && constraint == nil
		if speculate {
			defer func() {
				e.stats.speculation(final.Speculation)
				// A stop string, cancellation or early iterator exit can leave
				// verified tokens unconsumed. Limit reuse to the same boundary
				// ordinary decoding would have reached at this point.
				through := len(ids) + max(0, final.OutputTokens-1)
				if len(e.prefix) > through && (e.reuseLimit == 0 || e.reuseLimit > through) {
					e.reuseLimit = through
				}
			}()
		}
		var batch graph.BatchExecutor
		if turn != nil {
			if e.scheduler.batchLimit > 1 && e.draftTokens == 0 && deviceDraw == nil && len(media.spans) == 0 {
				batch, _ = e.run.(graph.BatchExecutor)
			}
			// Rebind before deferred checkpoint, media and cache cleanup,
			// including when the caller breaks the range or panics.
			defer turn.resume()
		}
		for range budget {
			var grouped []float32
			if batch != nil && len(input) > 0 {
				grouped, err = turn.resumeDecode(ctx, batch, input)
				if err != nil {
					e.resetPrefix()
					fail(err)
					return
				}
			} else if turn != nil {
				turn.resume()
			}
			if err := ctx.Err(); err != nil {
				fail(err)
				return
			}
			var id int
			switch {
			case final.OutputTokens == 0:
				id = draw(scores)
			case grouped != nil:
				final.BatchedTokens++
				id = draw(grouped)
			case deviceDraw != nil:
				id, err = deviceDraw(ctx, input[0])
			case len(verified) > 0:
				id, verified = verified[0], verified[1:]
			case speculate && budget-final.OutputTokens >= 2:
				verified, err = e.speculate(ctx, input[0], budget-final.OutputTokens, draw, &final.Speculation)
				if err == nil {
					id, verified = verified[0], verified[1:]
				}
			default:
				var logits []float32
				logits, err = e.advance(ctx, input, false)
				if err == nil {
					id = draw(logits)
				}
			}
			if err != nil {
				e.resetPrefix()
				fail(err)
				return
			}
			if err = ctx.Err(); err != nil {
				fail(err)
				return
			}
			if id < 0 {
				fail(errors.New("non-finite logits"))
				return
			}
			measurement.token(final.OutputTokens == 0)
			if turn != nil {
				// Release the executor even for invisible reasoning tokens.
				turn.pause()
			}
			if onToken != nil {
				onToken(id)
			}
			final.OutputTokens++
			input = []int{id}
			if constraint != nil {
				out, done, err := constraint.push(id, final.OutputTokens == budget)
				if err != nil {
					fail(err)
					return
				}
				if done {
					if !emit(out) {
						return
					}
					final.Finish = EndTurn
					break
				}
				continue
			}
			piece := e.tok.Piece(id)
			end := e.isEnd(id, piece)
			if piece == "" && !end {
				fail(fmt.Errorf("model selected undefined token %d", id))
				return
			}
			if recipient != nil {
				visible, call, err := recipient.Push(piece)
				if err != nil {
					fail(err)
					return
				}
				if call != nil {
					if pending != "" && !emit(Chunk{Text: strings.ToValidUTF8(pending, "\ufffd")}) {
						return
					}
					pending = ""
					if !emit(Chunk{ToolCall: call}) {
						return
					}
				}
				if !visible && !end {
					continue
				}
			}
			if end {
				final.Finish = EndTurn
				break
			}
			pending += piece
			text, rest, stop := splitOutput(pending, r.Stop)
			pending = rest
			if text != "" && !emit(Chunk{Text: text}) {
				return
			}
			if stop != "" {
				final.Finish = StopSequence
				final.Stop = stop
				break
			}
		}
		if pending != "" && !emit(Chunk{Text: strings.ToValidUTF8(pending, "\ufffd")}) {
			return
		}
		if turn != nil {
			turn.resume()
		}
		if (e.sessions.budget > 0 || turn != nil) && mark > 0 {
			final.SessionBytes = e.session.bytes(e.run.Session())
		}
		if stats != nil {
			final.CUDAGraphReplays = stats.GraphReplays() - before
			if turn != nil {
				final.CUDAGraphReplays -= turn.otherReplays
			}
		}
		yield(final, nil)
		measurement.completed = true
	}
}

// Never release a possible stop prefix or part of a multi-byte rune.
func splitOutput(s string, stops []string) (text, rest, stop string) {
	n := len(s)
	for _, seq := range stops {
		if i := strings.Index(s, seq); i >= 0 && i < n {
			n, stop = i, seq
		}
	}
	if stop != "" {
		return strings.ToValidUTF8(s[:n], "\ufffd"), "", stop
	}
	for _, seq := range stops {
		for i := min(len(seq)-1, len(s)); i > len(s)-n; i-- {
			if strings.HasSuffix(s, seq[:i]) {
				n = len(s) - i
				break
			}
		}
	}
	i := 0
	for i < n && utf8.FullRuneInString(s[i:n]) {
		_, k := utf8.DecodeRuneInString(s[i:n])
		i += k
	}
	return strings.ToValidUTF8(s[:i], "\ufffd"), s[i:], ""
}

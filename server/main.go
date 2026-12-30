// Command server exposes a single local checkpoint via Wingman's OpenAI API.
package main

import (
	"context"
	"errors"
	"flag"
	"log"
	"math"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman-engine/server/local"
	"github.com/adrianliechti/wingman/config"
	"github.com/adrianliechti/wingman/pkg/policy/noop"
	"github.com/adrianliechti/wingman/pkg/provider"
	"github.com/adrianliechti/wingman/server/openai"
	"github.com/go-chi/chi/v5"
)

func handler(name string, c provider.Completer) http.Handler {
	cfg := &config.Config{Policy: noop.New()}
	cfg.RegisterCompleter(name, c)
	return routes(cfg)
}

func imageHandler(name string, renderer provider.Renderer) http.Handler {
	cfg := &config.Config{Policy: noop.New()}
	cfg.RegisterRenderer(name, renderer)
	return routes(cfg)
}

func routes(cfg *config.Config) http.Handler {
	r := chi.NewMux()
	r.Route("/v1", openai.New(cfg).Attach)
	return http.MaxBytesHandler(r, 4<<20)
}

func main() {
	var opts engine.Options
	model := flag.String("model", engine.DefaultModel, "snapshot name in the shared models directory or explicit path")
	name := flag.String("name", "", "served model ID (defaults to directory name)")
	addr := flag.String("listen", "127.0.0.1:8080", "HTTP listen address, no authentication")
	metrics := flag.Bool("metrics", false, "expose generation counters and latency histograms at GET /metrics")
	flag.StringVar(&opts.Backend, "backend", "cpu", "cpu, metal or cuda")
	flag.IntVar(&opts.KVBits, "kv-bits", 32, "KV cache precision (32, 8 or 4)")
	flag.IntVar(&opts.Bits, "bits", 4, "weight bits (0, 4, 8), defaults to 0 for packages, embedding, ranking and speech models")
	imageBits := flag.Int("image-bits", 0, "GPU diffusion weight bits (0 for source, 4 or 8)")
	flag.IntVar(&opts.ExpertBits, "expert-bits", 0, "routed expert bits (4 or 8, 0 inherits -bits)")
	flag.IntVar(&opts.ExpertGroupSize, "expert-group-size", 0, "INT4 routed expert group size (32 or 64, default 32)")
	expertMiB := flag.Int64("expert-cache-mib", 0, "GPU MiB for Qwen4 or Gemma 4 routed experts (0 keeps all resident)")
	flag.StringVar(&opts.CacheDir, "cache", "", "packed weights (default WINGMAN_HOME/cache/weights, - disables)")
	flag.IntVar(&opts.Parallel, "parallel", 1, "maximum active text generations sharing the model")
	flag.IntVar(&opts.PrefillQuantum, "prefill-quantum", 0, "text prompt tokens per turn with -parallel > 1 (0 adapts to load)")
	sessionMiB := flag.Int64("session-cache-mib", 0, "extra MiB for idle conversations selected by prompt_cache_key")
	diskMiB := flag.Int64("session-disk-mib", 0, "MiB for persistent prompt snapshots (off by default)")
	flag.StringVar(&opts.SessionCacheDir, "session-cache-dir", "", "private prompt snapshot directory (default WINGMAN_HOME/cache/sessions)")
	flag.IntVar(&opts.Checkpoints, "checkpoints", 1, "prompt boundaries retained per conversation")
	flag.IntVar(&opts.CheckpointInterval, "checkpoint-interval", 0, "extra checkpoint every N text prompt tokens (requires -checkpoints >= 2)")
	flag.BoolVar(&opts.MTP, "mtp", false, "enable the built-in Qwen4, Mistral 5 or Inkling predictor")
	flag.BoolVar(&opts.SharedPrefix, "shared-prefix", false, "reuse prompt prefixes across trusted keys (requires -session-cache-mib)")
	flag.BoolVar(&opts.PagedKV, "paged-kv", false, "allocate linear KV memory in pages as the prompt grows")
	flag.BoolVar(&opts.GPUSampling, "gpu-sampling", false, "sample decode tokens on CUDA or Metal")
	flag.BoolVar(&opts.CUDAGraphs, "cuda-graphs", false, "capture and replay single-token target decoding on CUDA")
	flag.StringVar(&opts.DFlash2, "dflash2", "", "name or path of the matching Muse DFlash-2 assistant")
	flag.BoolVar(&opts.DraftTree, "draft-tree", false, "verify alternative Muse DFlash-2 branches on CUDA or Metal")
	flag.IntVar(&opts.DraftTokens, "draft-tokens", 0, "proposals per step")
	flag.IntVar(&opts.Context, "context", 0, "context length")
	sampling := flag.Bool("model-sampling", false, "use model-recommended sampling settings")
	flag.Parse()
	if *expertMiB < 0 || *expertMiB > math.MaxInt64>>20 {
		log.Fatal("invalid -expert-cache-mib")
	}
	opts.ExpertCacheBytes = *expertMiB << 20
	if *sessionMiB < 0 || *sessionMiB > math.MaxInt64>>20 {
		log.Fatal("invalid -session-cache-mib")
	}
	opts.SessionCacheBytes = *sessionMiB << 20
	if *diskMiB < 0 || *diskMiB > math.MaxInt64>>20 {
		log.Fatal("invalid -session-disk-mib")
	}
	opts.SessionDiskBytes = *diskMiB << 20
	if *model == "" {
		*model = engine.DefaultModel
	}
	if *name == "" {
		*name = filepath.Base(filepath.Clean(*model))
	}
	var api http.Handler
	explicit := false
	flag.Visit(func(f *flag.Flag) { explicit = explicit || f.Name == "bits" })
	if !explicit && engine.IsPackage(*model) {
		opts.Bits = 0
	}
	e, err := engine.Open(*model, opts)
	if errors.Is(err, engine.ErrSourceWeights) && !explicit {
		opts.Bits = 0
		e, err = engine.Open(*model, opts)
	}
	switch {
	case errors.Is(err, engine.ErrImageModel):
		if opts.ExpertCacheBytes > 0 {
			log.Fatal("-expert-cache-mib requires Qwen4 or Gemma 4 MoE")
		}
		if *imageBits != 0 && ((*imageBits != 4 && *imageBits != 8) || opts.Backend == "cpu") {
			log.Fatal("-image-bits requires 0 for source or 4 or 8 on a GPU")
		}
		if _, err := engine.Inspect(*model); err != nil {
			log.Fatal(err)
		}
		api = imageHandler(*name, local.NewRenderer(*model, opts.Backend, *imageBits))
	case err != nil:
		log.Fatal(err)
	case e.Task() == "speech" || e.Task() == "transcribe":
		defer e.Close()
		api = audioHandler(*name, e)
	case e.Task() != "generate":
		defer e.Close()
		api = encoderHandler(*name, e)
	default:
		defer e.Close()
		api = handler(*name, &local.Completer{Model: *name, Engine: e, ModelSampling: *sampling})
	}
	if *metrics {
		if e == nil || e.Task() != "generate" {
			log.Fatal("-metrics requires a text generation model")
		}
		api = withMetrics(api, e)
	}
	srv := &http.Server{
		Handler:           api,
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       2 * time.Minute,
	}
	listener, err := net.Listen("tcp", *addr)
	if err != nil {
		log.Fatal(err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	// Shutdown does not close upgraded WebSockets. Stop pending microphone
	// reads before waiting for the model to release the transcription slot.
	if e != nil && e.StreamsTranscription() {
		srv.BaseContext = func(net.Listener) context.Context { return ctx }
	}
	done := make(chan error, 1)
	go func() { done <- srv.Serve(listener) }()
	log.Printf("serving %s on http://%s/v1 (%s)", *name, listener.Addr(), opts.Backend)
	select {
	case <-ctx.Done():
		timeout, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		if err := srv.Shutdown(timeout); err != nil {
			srv.Close()
		}
	case err := <-done:
		if !errors.Is(err, http.ErrServerClosed) {
			log.Fatal(err)
		}
	}
}

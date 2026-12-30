// Command wingman inspects, packs and runs local models.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"os/signal"
	"time"

	engine "github.com/adrianliechti/wingman-engine"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, usage)
		os.Exit(2)
	}
	if err := run(os.Args[1], os.Args[2:]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

const usage = "usage: wingman models-dir | weights-dir | inspect [-model NAME_OR_DIR] [-verify] | pack [-model NAME_OR_DIR] -output DIR [options] | speech -input TEXT [-voice NAME] [-output FILE.wav | -pcm] | transcribe (-input FILE | -pcm) [-stream | -timestamps] | embed [options] | rerank [options] | decide [options] | image [-model NAME_OR_DIR] -prompt TEXT [-output FILE.png] | run [-model NAME_OR_DIR] -prompt TEXT [options]"

func run(command string, args []string) error {
	switch command {
	case "models-dir", "weights-dir":
		if len(args) != 0 {
			return fmt.Errorf("usage: wingman %s", command)
		}
		resolve := engine.ModelsDir
		if command == "weights-dir" {
			resolve = engine.WeightsDir
		}
		root, err := resolve()
		if err != nil {
			return err
		}
		_, err = fmt.Println(root)
		return err
	case "speech", "transcribe":
		return runAudio(command, args, os.Stdin, os.Stdout)
	case "embed", "rerank", "decide":
		return runEncoder(command, args, os.Stdin, os.Stdout)
	case "image":
		return generateImage(args)
	case "pack":
		return packModel(args, os.Stdout, os.Stderr)
	case "inspect", "run":
	default:
		fmt.Fprintln(os.Stderr, usage)
		os.Exit(2)
	}
	f := flag.NewFlagSet(command, flag.ExitOnError)
	dir := f.String("model", engine.DefaultModel, "snapshot name in the shared models directory or explicit path")
	if command == "inspect" {
		verify := f.Bool("verify", false, "verify all files and tensors of a Wingman package")
		f.Parse(args)
		if f.NArg() != 0 {
			return fmt.Errorf("unexpected argument %q", f.Arg(0))
		}
		if *verify {
			ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
			defer cancel()
			if err := engine.VerifyPack(ctx, *dir); err != nil {
				return err
			}
		}
		report, err := engine.Inspect(*dir)
		if err != nil {
			return err
		}
		encoder := json.NewEncoder(os.Stdout)
		encoder.SetIndent("", "  ")
		return encoder.Encode(report)
	}
	var opt engine.Options
	var req engine.Request
	f.StringVar(&opt.Backend, "backend", "cpu", "cpu, metal or cuda")
	f.BoolVar(&opt.PagedKV, "paged-kv", false, "allocate linear KV memory in pages as the prompt grows")
	f.BoolVar(&opt.GPUSampling, "gpu-sampling", false, "sample decode tokens on CUDA or Metal")
	f.BoolVar(&opt.CUDAGraphs, "cuda-graphs", false, "capture and replay single-token target decoding on CUDA")
	f.BoolVar(&opt.MTP, "mtp", false, "enable the built-in Qwen4, Mistral 5 or Inkling predictor")
	f.StringVar(&opt.DFlash2, "dflash2", "", "name or path of the matching Muse DFlash-2 assistant")
	f.BoolVar(&opt.DraftTree, "draft-tree", false, "verify alternative Muse DFlash-2 branches on CUDA or Metal")
	f.IntVar(&opt.DraftTokens, "draft-tokens", 0, "proposals per step (1-3 for Qwen4, 1 for Mistral, 1-7 for DSpark, 1-15 for DFlash-2)")
	f.IntVar(&opt.Context, "context", 0, "context length")
	f.IntVar(&opt.KVBits, "kv-bits", 32, "KV cache precision (32, 8 or 4)")
	f.IntVar(&opt.Bits, "bits", 4, "0 for stored precision (automatic for packages), 4/8 for Qwen4 and Gemma 4, 4 for shipped formats, 8 for Mistral INT8 dense")
	f.IntVar(&opt.ExpertBits, "expert-bits", 0, "Qwen4 or Gemma 4 routed expert bits (4 or 8, 0 inherits -bits)")
	f.IntVar(&opt.ExpertGroupSize, "expert-group-size", 0, "Qwen4 or Gemma 4 INT4 routed expert group size (32 or 64, default 32)")
	expertMiB := f.Int64("expert-cache-mib", 0, "GPU MiB for Qwen4 or Gemma 4 routed experts (0 keeps all resident)")
	f.StringVar(&opt.CacheDir, "cache", "", "packed weights (default WINGMAN_HOME/cache/weights, - disables)")
	prompt := f.String("prompt", "", "user prompt")
	var files []attachment
	f.Func("image", "local PNG, JPEG or GIF before the prompt (repeatable)", func(s string) error { files = append(files, attachment{path: s}); return nil })
	f.Func("video", "local video, sampled at 2 fps by ffmpeg (repeatable)", func(s string) error { files = append(files, attachment{path: s, video: true}); return nil })
	raw := f.Bool("raw", false, "skip chat formatting")
	f.IntVar(&req.MaxTokens, "max-tokens", 0, "maximum generated tokens (default 256, Mistral and high-effort Inkling 1024)")
	f.Float64Var(&req.Temperature, "temperature", 0, "sampling temperature, zero for greedy")
	f.BoolVar(&req.ModelSampling, "model-sampling", false, "use model-recommended sampling settings")
	f.IntVar(&req.TopK, "top-k", 0, "sample among the K highest-scoring tokens (0 disables)")
	f.Float64Var(&req.TopP, "top-p", 0, "nucleus sampling probability from 0 to 1 (0 disables)")
	f.Float64Var(&req.MinP, "min-p", 0, "minimum probability relative to the top token (0 disables)")
	f.Float64Var(&req.PresencePenalty, "presence-penalty", 0, "penalty for tokens already generated (-2 to 2)")
	f.Uint64Var(&req.Seed, "seed", 0, "sampling seed")
	f.BoolVar(&req.Thinking, "thinking", false, "request high reasoning effort")
	f.StringVar(&req.ReasoningEffort, "reasoning-effort", "", "off, minimal, low, medium, high, xhigh or max (overrides -thinking)")
	f.Func("stop", "stop sequence (repeatable)", func(s string) error { req.Stop = append(req.Stop, s); return nil })
	f.Parse(args)
	explicitBits := false
	f.Visit(func(f *flag.Flag) { explicitBits = explicitBits || f.Name == "bits" })
	if !explicitBits && engine.IsPackage(*dir) {
		opt.Bits = 0
	}
	if *expertMiB < 0 || *expertMiB > math.MaxInt64>>20 {
		return fmt.Errorf("invalid -expert-cache-mib")
	}
	opt.ExpertCacheBytes = *expertMiB << 20
	if *prompt == "" || f.NArg() != 0 {
		return fmt.Errorf("expected [-model NAME_OR_DIR] -prompt TEXT")
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	if len(files) > 0 {
		if *raw {
			return fmt.Errorf("media requires chat formatting")
		}
		budget := 128 << 20
		msg := engine.Message{Role: "user"}
		for _, file := range files {
			part, err := file.read(ctx, &budget)
			if err != nil {
				return fmt.Errorf("%s: %w", file.path, err)
			}
			msg.Parts = append(msg.Parts, part)
		}
		msg.Parts = append(msg.Parts, engine.Part{Text: *prompt})
		req.Messages = []engine.Message{msg}
	} else if *raw {
		req.Prompt = *prompt
	} else {
		req.Messages = []engine.Message{{Role: "user", Text: *prompt}}
	}
	start := time.Now()
	model, err := engine.Open(*dir, opt)
	if err != nil {
		return err
	}
	defer model.Close()
	fmt.Fprintf(os.Stderr, "loaded %s in %v\n", opt.Backend, time.Since(start).Round(time.Millisecond))
	start = time.Now()
	for chunk, err := range model.Generate(ctx, req) {
		if err != nil {
			return err
		}
		if chunk.Finish != "" {
			fmt.Println()
			if opt.ExpertCacheBytes > 0 {
				s := model.ExpertCacheStats()
				fmt.Fprintf(os.Stderr, "routed experts · %d/%d bytes on GPU · %d uploaded bytes · %d hits · %d misses\n", s.DeviceBytes, s.WeightBytes, s.UploadBytes, s.Hits, s.Misses)
			}
			if opt.CUDAGraphs {
				fmt.Fprintf(os.Stderr, "%d CUDA graph replays\n", chunk.CUDAGraphReplays)
			}
			if stats := chunk.Speculation; stats.Proposed > 0 {
				fmt.Fprintf(os.Stderr, "%d/%d draft tokens accepted (%.1f%%) · %d verifications\n", stats.Accepted, stats.Proposed, 100*float64(stats.Accepted)/float64(stats.Proposed), stats.Verifications)
			}
			fmt.Fprintf(os.Stderr, "%s · %d input · %d output · %v total\n", chunk.Finish, chunk.InputTokens, chunk.OutputTokens, time.Since(start).Round(time.Millisecond))
		} else if _, err = fmt.Print(chunk.Text); err != nil {
			return err
		}
	}
	return nil
}

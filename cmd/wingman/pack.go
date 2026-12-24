package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"os/signal"

	engine "github.com/adrianliechti/wingman-engine"
)

func packModel(args []string, out, status io.Writer) error {
	f := flag.NewFlagSet("pack", flag.ContinueOnError)
	f.SetOutput(status)
	var o engine.PackOptions
	dir := f.String("model", engine.DefaultModel, "original Qwen4 or Gemma 4 snapshot name or path")
	output := f.String("output", "", "new package directory (required unless -dry-run)")
	f.BoolVar(&o.DryRun, "dry-run", false, "report planned sizes without writing files (auto still runs calibration)")
	f.IntVar(&o.Bits, "bits", 4, "eligible dense matrices (0 source, 4 or 8)")
	f.IntVar(&o.ExpertBits, "expert-bits", 0, "routed experts (4 or 8, 0 inherits -bits)")
	f.IntVar(&o.ExpertGroupSize, "expert-group-size", 0, "INT4 routed expert group size (32 or 64, default 32)")
	f.StringVar(&o.CacheDir, "cache", "", "read existing weight cache (default WINGMAN_HOME/cache/weights, - disables)")
	f.StringVar(&o.Revision, "revision", "", "optional source revision to record")
	f.StringVar(&o.Table, "table", "", "Qwen4 on-disk lexical table (bf16 by default, fp8 or int4)")
	f.StringVar(&o.Profile, "profile", "uniform", "uniform, balanced (Qwen4) or auto (calibrated INT4/INT8)")
	budget := f.Int64("budget-mib", 0, "target decoder weight budget in MiB for auto")
	calibration := f.String("calibration", "", "UTF-8 text for auto (first 256 tokens from up to 64 KiB)")
	f.StringVar(&o.Backend, "backend", "", "calibration only, cpu (default), metal or cuda")
	if err := f.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return nil
		}
		return err
	}
	if f.NArg() != 0 {
		return fmt.Errorf("unexpected argument %q", f.Arg(0))
	}
	if *budget < 0 || *budget > math.MaxInt64>>20 {
		return fmt.Errorf("invalid -budget-mib")
	}
	o.BudgetBytes = *budget << 20
	if *calibration != "" {
		file, err := os.Open(*calibration)
		if err != nil {
			return err
		}
		b, err := io.ReadAll(io.LimitReader(file, engine.MaxCalibrationBytes+1))
		file.Close()
		if err != nil {
			return err
		}
		o.Calibration = string(b)
	}
	next := int64(0)
	o.Progress = func(done, total int64) {
		if total >= 1<<30 && (done >= next || done == total) {
			fmt.Fprintf(status, "writing weights %.2f / %.2f GiB\n", float64(done)/(1<<30), float64(total)/(1<<30))
			next = done + 1<<30
			if done == total {
				fmt.Fprintln(status, "verifying package")
			}
		}
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	if o.Profile == "auto" {
		fmt.Fprintln(status, "calibrating dense precision against an INT8 reference")
	}
	if !o.DryRun && o.Table == "fp8" {
		fmt.Fprintln(status, "FP8 conversion scans the source table for its scale before writing weights")
	}
	report, err := engine.Pack(ctx, *dir, *output, o)
	if err != nil {
		return err
	}
	encoder := json.NewEncoder(out)
	encoder.SetIndent("", "  ")
	return encoder.Encode(report)
}

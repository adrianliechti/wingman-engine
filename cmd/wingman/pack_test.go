package main

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	engine "github.com/adrianliechti/wingman-engine"
	"github.com/adrianliechti/wingman-engine/internal/testmodel"
)

func TestPackCommand(t *testing.T) {
	if err := packModel([]string{"-h"}, &bytes.Buffer{}, &bytes.Buffer{}); err != nil {
		t.Fatal(err)
	}
	src := t.TempDir()
	if err := testmodel.Write(src); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(t.TempDir(), "portable 8-bit")
	var stdout, stderr bytes.Buffer
	pack := func(args ...string) engine.PackReport {
		t.Helper()
		stdout.Reset()
		if err := packModel(append([]string{"-model", src, "-cache", "-"}, args...), &stdout, &stderr); err != nil {
			t.Fatalf("pack: %v %s", err, stderr.String())
		}
		var report engine.PackReport
		if err := json.Unmarshal(stdout.Bytes(), &report); err != nil {
			t.Fatal(err)
		}
		return report
	}
	plan := pack("-dry-run", "-table", "fp8", "-profile", "balanced", "-expert-group-size", "64")
	if plan.Bits != 4 || plan.Output != "" || plan.Table != "fp8" || len(plan.Int8Groups) != 1 {
		t.Fatal(plan)
	}
	input := filepath.Join(t.TempDir(), "example")
	if err := os.WriteFile(input, []byte("Calibration example"), 0600); err != nil {
		t.Fatal(err)
	}
	auto := pack("-dry-run", "-calibration", input, "-profile", "auto", "-budget-mib", "1")
	if auto.Calibration == nil || auto.Calibration.BudgetBytes != 1<<20 {
		t.Fatal(auto)
	}
	pkg := pack("-output", out, "-bits", "8", "-expert-bits", "4")
	if pkg.Output != out || pkg.ID == "" || pkg.Bits != 8 || pkg.ExpertBits != 4 {
		t.Fatal(pkg)
	}
	if err := engine.VerifyPack(context.Background(), out); err != nil {
		t.Fatal(err)
	}
	args := []string{"-model", out, "-cache", "-", "-prompt", "Hello", "-max-tokens", "4"}
	if err := run("run", args); err != nil {
		t.Fatal("automatic package precision", err)
	}
	if err := run("run", append(args, "-bits", "4")); err == nil {
		t.Fatal("accepted a conflicting -bits override")
	}
	for _, args := range [][]string{{}, {"-output", out}, {"-dry-run", "extra"}, {"-dry-run", "-budget-mib", "9223372036854775807"}, {"-calibration", out}} {
		if err := packModel(append([]string{"-model", src}, args...), &stdout, &stderr); err == nil {
			t.Fatalf("accepted %v", args)
		}
	}
}

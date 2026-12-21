// Command bench-agent times a first tool call, the follow-up and an
// identical retry. Run from the root of the Wingman Engine checkout.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"os"
	"os/exec"
	"os/signal"
	"regexp"
	"runtime"
	"strconv"
	"syscall"
	"time"
)

type config struct {
	size, backend, server string
	kv                    int
}

// Start one private server on an OS-assigned port. Use only the loopback
// address printed by this process and wait for it to exit on every path.
func (c config) run(ctx context.Context, body object, file string) (object, error) {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	window := "131072"
	if c.size == "256k" {
		window = "262144"
	}
	cmd := exec.CommandContext(ctx, c.server, "-model", "Qwen4-35B-A3B", "-name", "qwen", "-listen", "127.0.0.1:0",
		"-backend", c.backend, "-context", window, "-bits", "4", "-expert-group-size", "64", "-kv-bits", strconv.Itoa(c.kv))
	cmd.Cancel = func() error { return cmd.Process.Signal(os.Interrupt) }
	cmd.WaitDelay = 15 * time.Second
	if c.backend == "cuda" {
		cmd.Env = append(os.Environ(), "WINGMAN_CUDA_BATCH=2048", "WINGMAN_CUDA_FP16=1")
	} else {
		cmd.Env = append(os.Environ(), "WINGMAN_METAL_BATCH=512")
	}
	logs, err := cmd.StderrPipe()
	if err != nil {
		return nil, err
	}
	address := regexp.MustCompile(`serving qwen on (http://127\.0\.0\.1:[0-9]+/v1) `)
	start := time.Now()
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	ready := make(chan string, 1)
	done := make(chan error, 1)
	go func() {
		s := bufio.NewScanner(logs)
		s.Buffer(nil, 1<<20)
		for s.Scan() {
			if m := address.FindStringSubmatch(s.Text()); len(m) > 0 {
				select {
				case ready <- m[1]:
				default:
				}
			} else {
				fmt.Fprintln(os.Stderr, s.Text())
			}
		}
		if err := s.Err(); err != nil {
			cancel()
			cmd.Wait()
			done <- err
			return
		}
		done <- cmd.Wait()
	}()
	select {
	case err := <-done:
		if err == nil {
			err = errors.New("server exited before listening")
		}
		return nil, err
	case url := <-ready:
		opened := time.Since(start)
		defer func() { cancel(); <-done }()
		report, err := replay(ctx, url+"/responses", body, file, start)
		if err != nil {
			return nil, err
		}
		report["backend"], report["kv_bits"], report["size"] = c.backend, c.kv, c.size
		report["launch_to_listen_s"] = opened.Seconds()
		return report, nil
	}
}

func main() {
	log.SetFlags(0)
	defaultBackend := "cuda"
	if runtime.GOOS == "darwin" {
		defaultBackend = "metal"
	}
	var c config
	flag.StringVar(&c.backend, "backend", defaultBackend, "metal or cuda")
	flag.StringVar(&c.size, "size", "small", "small, 128k or 256k")
	flag.StringVar(&c.server, "server", "bin/wingman-server", "local Wingman Engine server executable")
	flag.IntVar(&c.kv, "kv-bits", 0, "KV precision (default 8 on Metal and 32 on CUDA)")
	from := flag.String("template", "", "Responses request JSON file, or - for stdin (default capture wingman exec locally)")
	readOnly := flag.Bool("read-only", false, "retain only the read tool for a separate experiment")
	emit := flag.Bool("prepare", false, "write the prepared request to stdout and skip inference")
	flag.Parse()
	if c.kv == 0 {
		c.kv = 32
		if c.backend == "metal" {
			c.kv = 8
		}
	}
	var manifest corpus
	if err := json.Unmarshal(sources, &manifest); err != nil {
		log.Fatal(err)
	}
	if _, ok := manifest.Cases[c.size]; !ok || flag.NArg() != 0 || (c.backend != "cuda" && c.backend != "metal") || (c.kv != 8 && c.kv != 32) {
		flag.Usage()
		os.Exit(2)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	data, err := template(ctx, *from)
	if err != nil {
		log.Fatal(err)
	}
	body, err := prepare(data, manifest, c.size, *readOnly)
	if err != nil {
		log.Fatal(err)
	}
	if !*emit {
		file, err := manifest.result()
		if err != nil {
			log.Fatal(err)
		}
		body, err = c.run(ctx, body, file)
		if err != nil {
			log.Fatal(err)
		}
	}
	if err := json.NewEncoder(os.Stdout).Encode(body); err != nil {
		log.Fatal(err)
	}
}

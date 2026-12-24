#!/bin/sh
# Run from the project root.
set -eu
target=$1
backend=$2
tags=""
export CGO_ENABLED=1
case "$backend" in
  cpu)
    # Enable Accelerate for the large speech matrix products on macOS.
    # task cli and task build-server still produce pure Go binaries.
    case "$(uname -s)/${WM_CHECKPOINT:-}" in
      Darwin/chatterbox-turbo|Darwin/whisper-large-v3-turbo) ;;
      *) export CGO_ENABLED=0 ;;
    esac
    ;;
  metal)
    [ "$(uname -s)" = Darwin ] || { echo "Metal requires macOS" >&2; exit 1; }
    if [ "$target" = test ]; then
      mkdir -p .cache
      clang -O3 -framework Foundation -framework Metal -framework MetalPerformanceShaders testdata/attention.m -o .cache/test-attention
      go run ./testdata/metal.go | .cache/test-attention
    fi
    ;;
  cuda)
    tags=cuda
    if ! command -v nvcc >/dev/null; then
      echo "CUDA builds require nvcc on PATH" >&2
      exit 1
    fi
    cuda_root=${CUDA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")}
    arch=${CUDA_ARCH:-native}
    fp4=0
    gpu_flags="-arch=$arch"
    case "$arch" in
      sm_120a|sm_121a) fp4=1; gpu_flags="-DWM_SM12_FP4=1 -gencode=arch=compute_${arch#sm_},code=$arch" ;;
    esac
    mkdir -p .cache
    if [ "$target" = test ]; then
      nvcc -O3 $gpu_flags testdata/attention.cu -o .cache/test-attention
      .cache/test-attention
      nvcc -O3 $gpu_flags testdata/tensor.cu -o .cache/test-tensor
      .cache/test-tensor
    fi
    if [ "$target" = test ] && [ "$fp4" = 1 ]; then
      nvcc -O3 $gpu_flags testdata/nvfp4.cu -o .cache/test-nvfp4
      .cache/test-nvfp4
      nvcc -O3 $gpu_flags testdata/inkling.cu -o .cache/test-inkling
      .cache/test-inkling
    fi
    lib=.cache/libwingman_cuda.a
    built_arch=$(cat .cache/cuda-arch 2>/dev/null || true)
    for input in internal/gpu/*.h internal/gpu/ops.def internal/gpu/*.cu internal/gpu/*.cuh \
        internal/kernels/*.h internal/kernels/*/*.h internal/kernels/*/*.inc \
        internal/kernels/*/*.cuh scripts/build.sh; do
      if [ "$input" -nt "$lib" ] || [ ! -s "$lib" ] || [ "$built_arch" != "$arch" ]; then
        nvcc --lib -O3 $gpu_flags -Xcompiler -fPIC internal/gpu/cuda.cu -o "$lib.tmp.a"
        mv "$lib.tmp.a" "$lib"
        printf '%s\n' "$arch" > .cache/cuda-arch
        break
      fi
    done
    # Include the archive checksum in the cgo cache key.
    export CGO_CFLAGS="-DWM_CUDA_BUILD=$(cksum < "$lib" | cut -d ' ' -f 1)"
    export CGO_LDFLAGS="-L$cuda_root/lib64"
    # cgo links the archive relative to the engine sources. For the CUDA
    # server, use the checkout that produced it instead of the module cache.
    if [ "$target" = server ]; then
      export GOWORK="$PWD/scripts/server.work"
    fi
    ;;
  *) echo "Expected BACKEND=cpu, metal or cuda" >&2; exit 2 ;;
esac
case "$target" in
  cli) exec go build -tags "$tags" -o bin/wingman ./cmd/wingman ;;
  server) cd server; exec go build -tags "$tags" -o ../bin/wingman-server . ;;
  bench-serving) export WINGMAN_SERVING="$backend"; exec go test -tags "$tags" -count=1 -timeout 60m -run '^TestServingThroughput$' -v . ;;
  bench-spec) export WINGMAN_SPEC="$backend"; exec go test -tags "$tags" -count=1 -timeout 60m -run '^TestSpeculativeThroughput$' -v . ;;
  bench-sampled) export WINGMAN_SAMPLED="$backend"; exec go test -tags "$tags" -count=1 -timeout 3h -run '^TestSampledThroughput$' -v . ;;
  bench)
    export WINGMAN_BENCH="$backend"
    timeout=30m
    # Filling an entire 128K window can take longer on a laptop.
    if [ "${WM_INTERVALS:-}" = 1 ]; then timeout=2h; fi
    exec go test -tags "$tags" -count=1 -timeout "$timeout" -run '^TestThroughput$' -v .
    ;;
  model-test) export WINGMAN_TEST_GPU="$backend" WINGMAN_TEST_MODEL="$WM_MODEL"; exec go test -tags "$tags" -count=1 -timeout 60m -run '^TestPretrained$' -v . ;;
  test) export WINGMAN_TEST_GPU="$backend"; exec go test -tags "$tags" -count=1 -run '^TestGPU' -v . ./internal/gpu ;;
  *) exit 2 ;;
esac

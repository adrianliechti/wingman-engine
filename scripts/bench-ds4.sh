#!/bin/sh
# Use the same public-domain novel as ds4's Qwen4 speed measurements.
set -eu
compare=0
if [ "${WM_COMPARE_KV:-}" = 1 ] || [ "${WM_COMPARE_WEIGHTS:-}" = 1 ] || [ "${WM_COMPARE_ACTIVATIONS:-}" = 1 ]; then compare=1; fi
if [ "$compare" = 1 ] && [ -n "${WM_INPUT:-}" ]; then
  exec ./scripts/build.sh bench "$WM_BACKEND"
fi
mkdir -p .cache
export WM_INPUT=.cache/promessi_sposi.txt
digest=f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f
if [ ! -f "$WM_INPUT" ]; then
  curl -fLsS --retry 3 -o "$WM_INPUT.part" \
    https://raw.githubusercontent.com/antirez/ds4/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/speed-bench/promessi_sposi.txt
  mv "$WM_INPUT.part" "$WM_INPUT"
fi
if command -v sha256sum >/dev/null; then
  printf '%s  %s\n' "$digest" "$WM_INPUT" | sha256sum -c -
else
  printf '%s  %s\n' "$digest" "$WM_INPUT" | shasum -a 256 -c -
fi
if [ "$compare" = 1 ]; then
  exec ./scripts/build.sh bench "$WM_BACKEND"
fi
export WM_LENGTHS=${WM_LENGTHS:-128,512,2048,8192,16384}
export WM_GREEDY=1
if [ "${WM_PREFILL_SWEEP:-}" = 1 ]; then
  export WM_GREEDY=0 WM_DECODE=8
elif [ "${WM_INTERVALS:-}" = 1 ]; then
  export WM_DECODE=128
else
  export WM_DECODE=96
fi
exec ./scripts/build.sh bench "$WM_BACKEND"

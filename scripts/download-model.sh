#!/bin/sh
# Download just the raw Hugging Face tensors and tokenizer used for inference.
set -eu
model=${1:-Qwen/Qwen4-35B-A3B}
dir=${2:-${model##*/}}
# Keep bare snapshot names and explicit paths consistent with engine.ModelPath.
case "$dir" in
  .|..|*/*) ;;
  *)
    root=${WINGMAN_MODELS:-${WINGMAN_HOME:-${HOME:?Set HOME, WINGMAN_HOME or WINGMAN_MODELS}/.wingman}/models}
    dir="${root%/}/$dir"
    ;;
esac
manifest=qwen4-files.txt
case "$model" in
  Qwen/Qwen-Image-2.1-Turbo) revision=fc13ba1986fcb905854dc8de2f52eee395f49b5b; manifest=qwen-image-21-turbo-files.txt ;;
  Qwen/Qwen-Image-2.1) revision=d26bb61231c349cf6b7896fa83353113880e1ba3; manifest=qwen-image-21-files.txt ;;
  Qwen/Qwen4-35B-A3B) revision=c93e56b88723044caa5fb44d752795e41f7a0cc8 ;;
  thinkingmachines/Inkling-2-Mini) revision=5703cc202c340ac1bfcaa761345d5fd4cfc1d21c; manifest=inkling-files.txt ;;
  meta-models/Muse-Glimmer-1.5-30B-NVFP4) revision=10be8b0abc62ea899ac715f7d9ad29517b203604; manifest=muse-nvfp4-files.txt ;;
  meta-models/Muse-Glimmer-1.5-30B-INT4) revision=a40eef960bfbb0afd41ced4ba1fc168f46d968bf; manifest=muse-files.txt ;;
  meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) revision=1966a87abdb368b106ae19d1382667ecf6d0b928; manifest=muse-int4-assistant-files.txt ;;
  meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) revision=29586efd3008f8df8f0c6fd573ec283e3cd85e43; manifest=muse-nvfp4-assistant-files.txt ;;
  mistralai/NemoChonk-Nano-95B-A7B-Preview) revision=8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07; manifest=mistral5-files.txt ;;
  *) echo "Supported snapshots: Qwen/Qwen-Image-2.1 and -Turbo, mistralai/NemoChonk-Nano-95B-A7B-Preview, Qwen/Qwen4-35B-A3B, thinkingmachines/Inkling-2-Mini, meta-models/Muse-Glimmer-1.5-30B-{INT4,NVFP4} (including -assistant)" >&2; exit 2 ;;
esac

fetch() {
  bytes=$1
  name=$2
  sha=$3
  case "$model" in
    Qwen/Qwen-Image-2.1*) file="$dir/$name" ;;
    *) file="$dir/${name##*/}" ;;
  esac
  if [ "${VERIFY:-0}" = 1 ]; then
    test -f "$file" || { echo "Missing $file" >&2; exit 1; }
    if command -v sha256sum >/dev/null; then
      printf '%s  %s\n' "$sha" "$file" | sha256sum -c -
    else
      printf '%s  %s\n' "$sha" "$file" | shasum -a 256 -c -
    fi
    return
  fi
  if [ -s "$file" ]; then
    if [ "$(wc -c < "$file")" -ne "$bytes" ]; then
      echo "Unexpected size of $file. Use a separate directory for each model." >&2
      exit 1
    fi
    return
  fi
  mkdir -p "${file%/*}"
  echo "Downloading $model/$name" >&2
  curl -fL --progress-bar --retry 4 --connect-timeout 15 -C - \
    -o "$file.part" "https://huggingface.co/$model/resolve/$revision/$name"
  test -s "$file.part"
  if [ "$(wc -c < "$file.part")" -ne "$bytes" ]; then
    echo "Incomplete file $file.part" >&2
    exit 1
  fi
  mv "$file.part" "$file"
}

mkdir -p "$dir"
while read -r size path hash; do
  fetch "$size" "$path" "$hash"
done < "$(dirname "$0")/$manifest"
printf 'Model ready in %s\n' "$dir"

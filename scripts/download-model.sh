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
if [ -e "$dir/wingman.json" ]; then
  echo "A Wingman package already exists at $dir. Use a different directory for downloads." >&2
  exit 1
fi
# The Go downloader embeds the same repository, revision and file list.
manifest=
for candidate in "$(dirname "$0")"/../pkg/download/manifests/*.txt; do
  read -r repo revision < "$candidate"
  if [ "$repo" = "$model" ]; then
    manifest=$candidate
    break
  fi
done
if [ -z "$manifest" ]; then
  echo "Unsupported snapshot: $model" >&2
  exit 2
fi

fetch() {
  bytes=$1
  name=$2
  sha=$3
  file="$dir/${name#tokenizer-compat/}"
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
  url="https://huggingface.co/$model/resolve/$revision/$name"
  echo "Downloading $model/$name" >&2
  # A single Gemma shard can be 50 GB. Resume interrupted transfers
  # from the partial file, including when a signed download URL expires.
  attempts=0
  while :; do
    if curl -fL --progress-bar --retry 4 --connect-timeout 15 -C - \
      -o "$file.part" "$url"; then
      break
    else
      status=$?
    fi
    case "$status" in
      18|28|56|92) ;;
      *) exit "$status" ;;
    esac
    attempts=$((attempts + 1))
    [ "$attempts" -le 4 ] || exit "$status"
    echo "Resuming $name after curl error $status" >&2
  done
  test -s "$file.part"
  if [ "$(wc -c < "$file.part")" -ne "$bytes" ]; then
    echo "Incomplete file $file.part" >&2
    exit 1
  fi
  mv "$file.part" "$file"
}

mkdir -p "$dir"
{
  read -r repo revision
  while read -r size path hash; do
    fetch "$size" "$path" "$hash"
  done
} < "$manifest"
printf 'Model ready in %s\n' "$dir"

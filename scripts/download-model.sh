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
manifest=qwen4-files.txt
case "$model" in
  openai/whisper-large-v3-turbo) revision=41f01f3fe87f28c78e2fbf8b568835947dd65ed9; manifest=whisper-large-v3-turbo-files.txt ;;
  mistralai/Voxtral-4B-TTS-2603) revision=b81be46c3777f88621676791b512bb01dc1cb970; manifest=voxtral-tts-files.txt ;;
  google/gemma-4-26B-A4B-it) revision=4d7ae4984b7db7de8f8457170b3f1a419ee76d52; manifest=gemma-4-26b-a4b-it-files.txt ;;
  google/gemma-4-26B-A4B) revision=24548b62aa021d562695c04aaf7758a1ea47990b; manifest=gemma-4-26b-a4b-files.txt ;;
  google/gemma-4-31B-it) revision=842da3794eaa0b77d5f08bae87a17459d91ff475; manifest=gemma-4-31b-it-files.txt ;;
  google/gemma-4-31B) revision=5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89; manifest=gemma-4-31b-files.txt ;;
  nvidia/Gemma-4-26B-A4B-NVFP4) revision=a19cfe00be84568a6867111c9a68c9c44fdcffe6; manifest=gemma-4-26b-a4b-nvfp4-files.txt ;;
  nvidia/Gemma-4-31B-IT-NVFP4) revision=4135a98a9b728a548947683219633b25682223ac; manifest=gemma-4-31b-it-nvfp4-files.txt ;;
  nvidia/Qwen4-35B-A3B-NVFP4) revision=00b1f612ea8c24739c2fc38d010d92ce54349e22; manifest=qwen4-nvfp4-files.txt ;;
  jinaai/jina-embeddings-v5.1-omni-small) revision=9bc22e8cfdcbea08fdf9c58e85a39eeda44a2a78; manifest=jina-embeddings-files.txt ;;
  jinaai/jina-reranker-v3.5) revision=e8a93f33f0b22108f8c2364f8484ce3422552fbc; manifest=jina-reranker-files.txt ;;
  jinaai/jina-decision-v1) revision=906212586beb86beec4c089b5ddaa214bbcf8294; manifest=jina-decision-files.txt ;;
  Qwen/Qwen-Image-2.1-Turbo) revision=fc13ba1986fcb905854dc8de2f52eee395f49b5b; manifest=qwen-image-21-turbo-files.txt ;;
  Qwen/Qwen-Image-2.1) revision=d26bb61231c349cf6b7896fa83353113880e1ba3; manifest=qwen-image-21-files.txt ;;
  Qwen/Qwen4-35B-A3B) revision=c93e56b88723044caa5fb44d752795e41f7a0cc8 ;;
  thinkingmachines/Inkling-2-Mini) revision=5703cc202c340ac1bfcaa761345d5fd4cfc1d21c; manifest=inkling-files.txt ;;
  meta-models/Muse-Glimmer-1.5-30B-NVFP4) revision=10be8b0abc62ea899ac715f7d9ad29517b203604; manifest=muse-nvfp4-files.txt ;;
  meta-models/Muse-Glimmer-1.5-30B-INT4) revision=a40eef960bfbb0afd41ced4ba1fc168f46d968bf; manifest=muse-files.txt ;;
  meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) revision=1966a87abdb368b106ae19d1382667ecf6d0b928; manifest=muse-int4-assistant-files.txt ;;
  meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) revision=29586efd3008f8df8f0c6fd573ec283e3cd85e43; manifest=muse-nvfp4-assistant-files.txt ;;
  mistralai/Voxtral-Mini-4B-Realtime-2602) revision=8160ae27f7475eb76809dc4ac296817a05fc60e8; manifest=voxtral-realtime-files.txt ;;
  mistralai/Mistral-Multimodal-Embed-1B) revision=bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff; manifest=mistral-multimodal-embed-files.txt ;;
  mistralai/NemoChonk-Nano-95B-A7B-Preview) revision=8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07; manifest=mistral5-files.txt ;;
  *) echo "Supported snapshots: openai/whisper-large-v3-turbo, mistralai/Voxtral-4B-TTS-2603, google/gemma-4-{26B-A4B,31B} (including -it), nvidia/{Gemma-4-26B-A4B,Gemma-4-31B-IT,Qwen4-35B-A3B}-NVFP4, jinaai/jina-embeddings-v5.1-omni-small, jinaai/jina-reranker-v3.5, jinaai/jina-decision-v1, Qwen/Qwen-Image-2.1 and -Turbo, mistralai/Voxtral-Mini-4B-Realtime-2602, mistralai/Mistral-Multimodal-Embed-1B, mistralai/NemoChonk-Nano-95B-A7B-Preview, Qwen/Qwen4-35B-A3B, thinkingmachines/Inkling-2-Mini, meta-models/Muse-Glimmer-1.5-30B-{INT4,NVFP4} (including -assistant)" >&2; exit 2 ;;
esac

fetch() {
  bytes=$1
  name=$2
  sha=$3
  case "$model" in
    Qwen/Qwen-Image-2.1*|jinaai/*|mistralai/Voxtral-4B-TTS-2603) file="$dir/$name" ;;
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
while read -r size path hash; do
  fetch "$size" "$path" "$hash"
done < "$(dirname "$0")/$manifest"
printf 'Model ready in %s\n' "$dir"

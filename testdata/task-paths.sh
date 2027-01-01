#!/bin/sh
# Check Task's own variable expansion against an offline model. A parent
# "task test" exports its resolved model, which would mask the child settings.
set -eu
unset MODEL MODEL_ROOT REPO WM_REPO WM_MODEL WM_MODEL_ROOT WM_HOME WINGMAN_MODELS WINGMAN_HOME
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
app="$tmp/app home"
shared="$tmp/shared models"
name="wingman-path-test"
go run ./testdata/tiny.go "$app/models/$name"
ln -s "$app/models" "$shared"

inspect() {
    task --silent inspect "REPO=fixture/$name" "$@" >/dev/null
}
WINGMAN_HOME="$app" inspect
inspect WINGMAN_HOME="$app"
WINGMAN_MODELS="$shared" inspect
inspect WINGMAN_MODELS="$shared"
WINGMAN_HOME="$tmp/unused" WINGMAN_MODELS="$shared" inspect
inspect WINGMAN_HOME="$tmp/unused" WINGMAN_MODELS="$shared"
WINGMAN_HOME="$tmp/unused" inspect WINGMAN_HOME="$app" MODEL="$name"
WINGMAN_MODELS="$tmp/unused" inspect WINGMAN_MODELS="$shared" MODEL="$name"

# An exported model loads by name in the same shared directory. The
# package carries its own precision and never invokes the downloader.
task --silent pack WINGMAN_MODELS="$shared" MODEL="$name" BITS=8 OUTPUT="$shared/standalone" >/dev/null
task --silent verify WINGMAN_MODELS="$shared" MODEL=standalone >/dev/null

# Exercise the run command and the downloader without building over a
# developer's CLI or contacting Hugging Face.
unset BITS WM_BITS CHECKPOINT WM_CHECKPOINT SOURCE_ONLY
mkdir -p "$tmp/bin" "$tmp/scripts" "$tmp/pkg/download/manifests"
cp Taskfile.yml "$tmp/"
cp scripts/download-model.sh "$tmp/scripts/"
cd "$tmp"
printf '#!/bin/sh\nexit 0\n' >scripts/build.sh
cat >bin/wingman <<'EOF'
#!/bin/sh
printf '%s %s' "$1" "$WM_BITS"
EOF
chmod +x scripts/build.sh bin/wingman
run_alias() {
    task --silent run "REPO=$1" "MODEL=$app/models/$name" BACKEND=cpu
}
test "$(run_alias jinaai/jina-embeddings-v5.1-omni-small)" = 'embed 0'
test "$(run_alias jinaai/jina-reranker-v3.5)" = 'rerank 0'
test "$(run_alias jinaai/jina-decision-v1)" = 'decide 4'
test "$(run_alias mistralai/Voxtral-4B-TTS-2603)" = 'speech 0'
test "$(run_alias mistralai/Voxtral-Mini-4B-Realtime-2602)" = 'transcribe 0'
test "$(run_alias mistralai/Mistral-Multimodal-Embed-1B)" = 'embed 0'
test "$(run_alias openai/whisper-large-v3-turbo)" = 'transcribe 0'
test "$(run_alias google/gemma-4-26B-A4B-it)" = 'run 4'
test "$(task --silent run REPO=fixture/standalone WINGMAN_MODELS="$shared" BACKEND=cpu)" = 'run 0'
test "$(task --silent run REPO=fixture/standalone WINGMAN_MODELS="$shared" BITS=8 BACKEND=cpu)" = 'run 8'

# The preparation step must not prepend a status line to binary stdout.
mkdir "$shared/Voxtral-4B-TTS-2603"
printf abc >"$shared/Voxtral-4B-TTS-2603/params.json"
echo "mistralai/Voxtral-4B-TTS-2603 revision" >pkg/download/manifests/voxtral-tts-files.txt
echo "3 params.json ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" >>pkg/download/manifests/voxtral-tts-files.txt
test "$(task --silent run REPO=mistralai/Voxtral-4B-TTS-2603 WINGMAN_MODELS="$shared" BACKEND=cpu 2>"$tmp/prepare.log")" = 'speech 0'
grep -q 'Model ready' "$tmp/prepare.log"

# Simulate a partial transfer of a nested adapter followed by a resume.
cat >bin/curl <<'EOF'
#!/bin/sh
set -eu
while [ "$1" != -o ]; do shift; done
if [ ! -s "$2" ]; then
    printf a >"$2"
    exit 18
fi
test "$(cat "$2")" = a
printf bc >>"$2"
EOF
chmod +x bin/curl
path=adapters/retrieval/adapter_model.safetensors
echo "jinaai/jina-embeddings-v5.1-omni-small revision" >pkg/download/manifests/jina-embeddings-files.txt
echo "3 $path ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" >>pkg/download/manifests/jina-embeddings-files.txt
repo=jinaai/jina-embeddings-v5.1-omni-small
PATH="$tmp/bin:$PATH" scripts/download-model.sh "$repo" "$shared/omni" >"$tmp/download.log" 2>&1 || {
    cat "$tmp/download.log" >&2
    exit 1
}
test "$(cat "$shared/omni/$path")" = abc
VERIFY=1 scripts/download-model.sh "$repo" "$shared/omni" >/dev/null

# Preset voice files also have to retain their subdirectory.
path=voice_embedding/casual_male.pt
echo "3 $path ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" >>pkg/download/manifests/voxtral-tts-files.txt
repo=mistralai/Voxtral-4B-TTS-2603
PATH="$tmp/bin:$PATH" scripts/download-model.sh "$repo" "$shared/Voxtral-4B-TTS-2603" >"$tmp/voices.log" 2>&1 || {
    cat "$tmp/voices.log" >&2
    exit 1
}
test "$(cat "$shared/Voxtral-4B-TTS-2603/$path")" = abc
VERIFY=1 scripts/download-model.sh "$repo" "$shared/Voxtral-4B-TTS-2603" >/dev/null

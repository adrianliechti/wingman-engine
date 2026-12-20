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

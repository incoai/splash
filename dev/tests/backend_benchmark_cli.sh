#!/bin/sh
# backend-benchmark serves its --max-context as serve does (model::servedFor):
# one past the model's YaRN window fails before a device or metallib is opened.
set -eu
binary=$1
configs=$2/qwen3.8-27b
work=$(mktemp -d "${TMPDIR:-/tmp}/splash-benchmark-cli.XXXXXX")
trap 'rm -rf "$work"' EXIT HUP INT TERM

# An MLX Qwen3.8-27B's record and configurations, all the benchmark reads of a
# model before it opens Metal.
model=$work/model
mkdir -p "$model/draft"
echo '{"version":1,"model":"mlx-community/Qwen3.8-27B-4bit","target_format":"mlx-affine","vision_format":"none"}' \
    >"$model/model.json"
cp "$configs/config.json" "$model/config.json"
cp "$configs/draft/config.json" "$model/draft/config.json"

status=0
"$binary" "$work/missing.metallib" "$model" --max-context 1010001 >"$work/out" 2>"$work/err" || status=$?
if [ "$status" -ne 1 ] ||
    ! grep -Fqx 'backend-benchmark: Qwen3.8-27B serves at most 1010000 tokens of context' "$work/err"; then
    echo 'backend-benchmark did not refuse a context past the YaRN window as serve does' >&2
    cat "$work/err" >&2
    exit 1
fi
test ! -s "$work/out"

# --prompts gives the chat requests in the model's own tokens: seven lines, every
# token inside the model's vocabulary (Qwen3.8-27B's 248320), else refused
# before a device or metallib is opened.
refuses_prompts() {
    status=0
    "$binary" "$work/missing.metallib" "$model" --prompts "$work/prompts" >"$work/out" 2>"$work/err" || status=$?
    if [ "$status" -ne 1 ] || ! grep -Fqx "backend-benchmark: $1" "$work/err" || [ -s "$work/out" ]; then
        echo "backend-benchmark did not refuse these --prompts: $1" >&2
        cat "$work/err" >&2
        exit 1
    fi
}
printf '1 2 3\n4\n5\n6\n7\n8\n' >"$work/prompts"
refuses_prompts '--prompts takes 7 lines of tokens: the decode prompt and the 6 transcript requests'
printf '1 2 3\n4\n5\n6\n7\n8\n248320 9\n' >"$work/prompts"
refuses_prompts "--prompts token 248320 lies outside the model's vocabulary of 248320 tokens"
# The output must not overwrite the reference dump being rescored.
mkdir "$work/reference"
ln -s "$work/reference" "$work/alias"
for output in "$work/reference" "$work/alias"; do
    status=0
    "$binary" "$work/missing.metallib" "$model" --scenario logits \
        --logits-from "$work/reference" --logits "$output" >"$work/out" 2>"$work/err" || status=$?
    if [ "$status" -ne 1 ] || ! grep -Fqx 'backend-benchmark: --logits and --logits-from must name different directories' "$work/err"; then
        echo 'backend-benchmark did not refuse to overwrite the reference logits' >&2
        cat "$work/err" >&2
        exit 1
    fi
    test ! -s "$work/out"
done

# --max-memory takes a size as serve's does; anything else is refused before a
# device or metallib is opened.
for value in 0 -1 1x 1.5G 24GB ''; do
    status=0
    "$binary" "$work/missing.metallib" "$model" --max-memory "$value" >"$work/out" 2>"$work/err" || status=$?
    if [ "$status" -ne 1 ] || ! grep -Fqx 'backend-benchmark: --max-memory takes a size such as 24G' "$work/err" ||
        [ -s "$work/out" ]; then
        echo "backend-benchmark did not refuse --max-memory '$value'" >&2
        cat "$work/err" >&2
        exit 1
    fi
done
echo 'backend-benchmark CLI validation: PASS'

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

refuses() {
    message=$1
    shift
    status=0
    "$binary" "$work/missing.metallib" "$model" "$@" >"$work/out" 2>"$work/err" || status=$?
    if [ "$status" -ne 1 ] || ! grep -Fqx "backend-benchmark: $message" "$work/err" || [ -s "$work/out" ]; then
        echo "backend-benchmark did not refuse $*" >&2
        cat "$work/err" >&2
        exit 1
    fi
}
refuses 'Qwen3.8-27B serves at most 1010000 tokens of context' --max-context 1010001
# Each context ends with the decode prompt.
refuses "--context-lengths takes lengths that hold the decode prompt's 39 tokens" --context-lengths 32

# --prompts gives the chat requests in the model's own tokens: seven lines, every
# token inside the model's vocabulary (Qwen3.8-27B's 248320), else refused
# before a device or metallib is opened.
printf '1 2 3\n4\n5\n6\n7\n8\n' >"$work/prompts"
refuses '--prompts takes 7 lines of tokens: the decode prompt and the 6 transcript requests' --prompts "$work/prompts"
printf '1 2 3\n4\n5\n6\n7\n8\n248320 9\n' >"$work/prompts"
refuses "--prompts token 248320 lies outside the model's vocabulary of 248320 tokens" --prompts "$work/prompts"
# The output must not overwrite the reference dump being rescored.
mkdir "$work/reference"
ln -s "$work/reference" "$work/alias"
for output in "$work/reference" "$work/alias"; do
    refuses '--logits and --logits-from must name different directories' \
        --scenario logits --logits-from "$work/reference" --logits "$output"
done
echo 'backend-benchmark CLI validation: PASS'

#!/bin/sh
# teacher-logits writes each window's logits to OUTPUT-END.f32, so two windows
# with one END would write one file, the later window's over the earlier's:
# they are refused before the token file, a device or a metallib is opened.
set -eu
binary=$1
work=$(mktemp -d "${TMPDIR:-/tmp}/splash-teacher-logits-cli.XXXXXX")
trap 'rm -rf "$work"' EXIT HUP INT TERM

run() {
    status=0
    "$binary" "$work/missing.metallib" "$work/model" "$work/tokens" "$work/logits" "$@" \
        >"$work/out" 2>"$work/err" || status=$?
}

run --window 64:8 --window 64:16
if [ "$status" -ne 1 ] ||
    ! grep -Fqx 'teacher-logits: --window arguments must have distinct END values (repeated 64)' "$work/err" ||
    [ -s "$work/out" ]; then
    echo 'teacher-logits did not refuse two windows with one END' >&2
    cat "$work/err" >&2
    exit 1
fi

# Windows with distinct ENDs pass on to the token file, which is missing here.
run --window 64:8 --window 72:16
if [ "$status" -ne 1 ] ||
    ! grep -Fqx "teacher-logits: cannot read uint32 token ids from $work/tokens" "$work/err"; then
    echo 'teacher-logits refused windows with distinct ENDs' >&2
    cat "$work/err" >&2
    exit 1
fi
# An explicitly supplied empty capture cannot stand in for the target's rows.
: > "$work/empty.f32"
run --window 64:8 --captured-rows "$work/empty.f32"
if [ "$status" -ne 1 ] ||
    ! grep -Fqx 'teacher-logits: --captured-rows requires a nonempty file' "$work/err" ||
    [ -s "$work/out" ]; then
    echo 'teacher-logits did not refuse an empty capture file' >&2
    cat "$work/err" >&2
    exit 1
fi
# These fp32 values have zero low halves, but none is a finite bf16.
for bits in '\0000\0000\0300\0177' '\0000\0000\0200\0177' '\0000\0000\0200\0377'; do
    printf '%b' "$bits" > "$work/nonfinite.f32"
    run --window 64:8 --captured-rows "$work/nonfinite.f32"
    if [ "$status" -ne 1 ] ||
        ! grep -Fqx 'teacher-logits: --captured-rows holds a non-finite value' "$work/err" ||
        [ -s "$work/out" ]; then
        echo 'teacher-logits did not refuse a non-finite capture' >&2
        cat "$work/err" >&2
        exit 1
    fi
done
echo 'teacher-logits CLI validation: PASS'

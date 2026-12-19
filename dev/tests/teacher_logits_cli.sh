#!/bin/sh
# teacher-logits writes each window's logits to OUTPUT-END.f32, so two windows
# with one END would write one file, the later window's over the earlier's:
# they are refused before the token file, a device or a metallib is opened.
# So are an invalid --max-memory or --cycle-rows, a window field past 32 bits,
# and a window whose ROWS is not a multiple of a cycle's rows.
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

rejects() {
    expected=$1
    shift
    run "$@"
    if [ "$status" -ne 1 ] || ! grep -Fq -- "$expected" "$work/err" || [ -s "$work/out" ]; then
        echo "teacher-logits did not refuse $*: $expected" >&2
        cat "$work/err" >&2
        exit 1
    fi
}
for value in 0 -1 1x 1.5G ''; do
    rejects '--max-memory takes a size such as 24G' --window 9:8 --max-memory "$value"
done
for value in 0 -1 x ''; do
    rejects '--cycle-rows must be a positive integer' --window 9:8 --cycle-rows "$value"
done
# Past 2^32 a count is refused before it narrows: 2^32 would wrap to 0, a
# cycle's divisor, and 2^32 + 1 to 1.
for value in 9 4294967296 4294967297; do
    rejects '--cycle-rows takes 1 to 8' --window 9:8 --cycle-rows "$value"
done
rejects "a window's END takes 1 to 4294967295" --window 4294967296:8
rejects "a window's ROWS takes 1 to 4294967295" --window 9:4294967304
# A window's ROWS is a multiple of a cycle's rows, whichever option comes
# first; a valid window reaches the token file.
rejects "a window's ROWS must be a multiple of 8" --window 9:4
rejects "a window's ROWS must be a multiple of 3" --window 9:4 --cycle-rows 3
rejects "a window's ROWS must be a multiple of 3" --cycle-rows 3 --window 9:4
rejects 'cannot read uint32 token ids' --window 9:4 --cycle-rows 2
echo 'teacher-logits CLI validation: PASS'

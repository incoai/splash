#!/bin/sh
# Invalid benchmark arguments must fail before a device or metallib is opened.
set -eu
binary=$1
work=$(mktemp -d "${TMPDIR:-/tmp}/splash-sweep-cli.XXXXXX")
trap 'rm -rf "$work"' EXIT HUP INT TERM

reject() {
    expected=$1
    shift
    status=0
    "$binary" "$work/missing.metallib" "$@" >"$work/out" 2>"$work/err" || status=$?
    if [ "$status" -ne 70 ] || ! grep -Fq -- "$expected" "$work/err"; then
        echo "attention-sweep accepted or misclassified arguments: $*" >&2
        cat "$work/err" >&2
        exit 1
    fi
    test ! -s "$work/out"
}

for value in 0 65 100 -1 4294967296 4294967297 1x '' '1,' ',1' '1,,4'; do
    reject '--lanes requires integers' --lanes "$value"
done
for value in 0 -1 4294967296 1x ''; do
    reject '--repeat requires integers' --repeat "$value"
done
for value in -1 1048576 4294967296 10x '' '0,'; do
    reject '--histories requires integers' --histories "$value"
done
for value in 0 2049 -1 1x '' '64,'; do
    reject '--rows requires integers' --rows "$value"
done
for value in typo '' '27b,' '27b,typo' ',35b' flint 'flint-window,' glimmer 'glimmer-full,' inkling 'inkling-full,'; do
    reject '--shapes takes 27b, 35b, 122b, fn, q4, flint-window, flint-full, glimmer-window, glimmer-full, inkling-window or inkling-full' --shapes "$value"
done
for value in 0 16384 -1 1x ''; do
    reject '--extent-pages requires integers' --extent-pages "$value"
done
for option in --histories --rows --lanes --repeat --shapes --phases --compare-metallib --extent-pages --qsa; do
    reject "$option requires a value" "$option"
done
reject '--phases takes both, verify or prefill' --phases typo
reject '--qsa takes shared, independent, overlapping, pages or indexer' --qsa typo
reject '--qsa needs --shapes with fn or q4' --qsa shared --shapes 27b,35b
reject '--located needs --qsa' --located --shapes fn
reject 'unknown option --unknown' --unknown 1
# The 27B's INT8 extents hold whole 128-page alignment units.
reject 'does not hold whole alignment units' --shapes 27b --extent-pages 448
# Valid values must reach the final sentinel, still without opening Metal.
reject 'unknown option --sentinel' \
    --lanes 1,2,3,4 --histories 0,2048,131072 --rows 1,64,2048 --repeat 1 \
    --shapes 27b,35b,fn,q4,flint-window,flint-full,glimmer-window,glimmer-full,inkling-window,inkling-full --qsa pages --located --extent-pages 512 --sentinel 1
echo 'attention-sweep CLI validation: PASS'

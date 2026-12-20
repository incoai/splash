#!/bin/sh
# Compile and run just the two synthetic sparse VSA tests. No model needed.
set -eu
if [ "$#" -gt 1 ]; then
    echo "Usage: sh tools/check_metal.sh [splash-engine-root]" >&2
    exit 2
fi
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
cd "${1:-$here/../../../..}"
if [ ! -f dev/tests/engine/video_vsa_residual_metal_test.mm ]; then
    echo "Missing sparse engine tests. Check that the engine checkout includes the Pika-6 changes." >&2
    exit 1
fi
if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
    echo "Native tests need Apple Silicon and macOS. For offline checks use tools/verify_handoff.py." >&2
    exit 1
fi
if [ -z "${DEVELOPER_DIR:-}" ] && [ -d /Applications/Xcode.app/Contents/Developer ]; then
    export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
fi
xcodebuild -showComponent MetalToolchain || echo "Checking the selected Metal compiler directly." >&2
xcrun -sdk macosx metal --version
make -j"${JOBS:-5}" build/splash build/splash.metallib \
    build/engine-tests/video-vsa-sparse build/engine-tests/video-vsa-residual
build/engine-tests/video-vsa-sparse
result=$(MTL_SHADER_VALIDATION=1 build/engine-tests/video-vsa-residual build/splash.metallib) || {
    echo "$result" >&2
    exit 1
}
echo "$result"
echo "$result" | grep -q 'video_vsa_residual_metal_test: PASS' || {
    echo "No Metal PASS reported. Check the GPU family and test log." >&2
    exit 1
}

#!/usr/bin/env bash
# Build the patched FFmpeg (shared libs only) and the cd_extractor Python binding.
#
# The FFmpeg tree under ffmpeg/FFmpeg is upstream 571dd04ca2 plus the changes in
# codecide_changes.diff: H.264 compressed-domain side data (MVs, NZC, MB type),
# an entropy-only mode that skips pixel reconstruction, and temporal/spatial
# selective reconstruction. Only decoding is used, so no external codec libs.
#
# Usage:  bash ffmpeg/build.sh            (from the repo root, with the env active)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/FFmpeg"
JOBS="${JOBS:-$(nproc)}"

cd "$SRC"
if [ ! -f ffbuild/config.mak ]; then
  ./configure --enable-shared --disable-static --disable-programs --disable-doc
fi
make -j"$JOBS"

cd "$HERE"
FFMPEG_ROOT="$SRC" python -m pip install --no-build-isolation -e .
python -c "import cd_extractor; print('cd_extractor OK:', cd_extractor.__file__)"

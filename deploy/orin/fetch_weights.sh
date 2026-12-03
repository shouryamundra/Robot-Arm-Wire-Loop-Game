#!/bin/bash
# Download the Fast-FoundationStereo weights (71 MB) from NVIDIA's Hugging Face page, pinned to the revision this code was tested with.
# Terms: NVIDIA Open Model Agreement (see weights/README.md).
set -euo pipefail
cd "$(dirname "$0")"
REV=53a84e28a368f37e699776250215fcb450d6a109
SHA=7aee85948373da62b0503c2542507129a3e7cab9d97d10e6790d89512a7db214
OUT=weights/model.pth
if [ -f "$OUT" ] && echo "$SHA  $OUT" | sha256sum -c --status; then echo "weights already present and correct: $OUT"; exit 0; fi
mkdir -p weights
curl -L --fail --retry 3 -o "$OUT.part" "https://huggingface.co/nvidia/c-fast-foundationstereo/resolve/$REV/model_best_bp2_serialize.pth"
echo "$SHA  $OUT.part" | sha256sum -c --status || { echo "checksum mismatch, not installed (left in $OUT.part)" >&2; exit 1; }
mv "$OUT.part" "$OUT"
echo "weights saved to $OUT"

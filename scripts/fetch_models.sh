#!/usr/bin/env bash
# Download the speech models and the Piper binary into models/ and verify size + SHA-256.
#
#   scripts/fetch_models.sh            download what is missing or corrupt
#   scripts/fetch_models.sh --check    only verify, never download (exit 1 if anything is off)
#   scripts/fetch_models.sh --no-piper skip the Piper binary (models only)
#
# Environment: MODELS_DIR (default: <repo>/models), KEEP_FULL_PIPER=1 (do not prune unused Piper files).
# The Dockerfile runs this script in a build stage and bakes the result into the image (decision D15).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="${MODELS_DIR:-$ROOT/models}"
CHECK_ONLY=0
WITH_PIPER=1
for arg in "$@"; do
  case "$arg" in
    --check) CHECK_ONLY=1 ;;
    --no-piper) WITH_PIPER=0 ;;
    -h|--help) sed -n '2,10p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

HF_WHISPER="https://huggingface.co/ggerganov/whisper.cpp/resolve/main"
HF_VOICES="https://huggingface.co/rhasspy/piper-voices/resolve/main"
PIPER_URL="https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_linux_x86_64.tar.gz"

# name | url | bytes | sha256   (model hashes match the LFS oid published by Hugging Face)
FILES=(
  "ggml-base-q5_1.bin|$HF_WHISPER/ggml-base-q5_1.bin|59707625|422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898"
  "en_US-lessac-medium.onnx|$HF_VOICES/en/en_US/lessac/medium/en_US-lessac-medium.onnx|63201294|5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f"
  "en_US-lessac-medium.onnx.json|$HF_VOICES/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json|4885|efe19c417bed055f2d69908248c6ba650fa135bc868b0e6abb3da181dab690a0"
  "id_ID-news_tts-medium.onnx|$HF_VOICES/id/id_ID/news_tts/medium/id_ID-news_tts-medium.onnx|63221984|8c57c071ceef15308b56d7a6860b096d4c85d18195ad62fb118bfa7e7e48163f"
  "id_ID-news_tts-medium.onnx.json|$HF_VOICES/id/id_ID/news_tts/medium/id_ID-news_tts-medium.onnx.json|6141|aaf5db003f2cfcd478340b52abe7cdea2f68dbdfe503c677f03470fa4f90b8fd"
)
# GitHub publishes no digest for this tarball: size and SHA-256 were taken from the release asset itself.
PIPER_BYTES=26460462
PIPER_SHA256="a50cb45f355b7af1f6d758c1b360717877ba0a398cc8cbe6d2a7a3a26e225992"

bad=0
say() { printf '%s\n' "$*"; }
size_of() { stat -c %s "$1" 2>/dev/null || echo 0; }
sha_of() { sha256sum "$1" | cut -d' ' -f1; }

# verify FILE BYTES SHA -> 0 when both match
verify() {
  [ -f "$1" ] && [ "$(size_of "$1")" = "$2" ] && [ "$(sha_of "$1")" = "$3" ]
}

download() { # URL DEST
  curl -fL --retry 3 --retry-delay 2 --connect-timeout 20 --progress-bar -o "$2" "$1"
}

fetch() { # NAME URL BYTES SHA
  local name="$1" url="$2" bytes="$3" sha="$4" dest="$DIR/$1"
  if verify "$dest" "$bytes" "$sha"; then
    say "ok       $name ($bytes bytes, sha256 verified)"
    return
  fi
  if [ "$CHECK_ONLY" = 1 ]; then
    say "MISSING  $name (absent, wrong size or wrong checksum)"; bad=1; return
  fi
  say "download $name"
  download "$url" "$dest.part"
  if verify "$dest.part" "$bytes" "$sha"; then
    mv "$dest.part" "$dest"
    say "ok       $name (downloaded and verified)"
  else
    say "FAILED   $name: expected $bytes bytes / $sha, got $(size_of "$dest.part") bytes / $(sha_of "$dest.part")" >&2
    rm -f "$dest.part"; bad=1
  fi
}

piper_works() { # a failed run of the binary means missing libraries or a wrong platform
  [ -x "$DIR/piper/piper" ] && "$DIR/piper/piper" --help >/dev/null 2>&1
}

fetch_piper() {
  if piper_works; then say "ok       piper/piper (runs)"; return; fi
  if [ "$CHECK_ONLY" = 1 ]; then say "MISSING  piper/piper (absent or does not run)"; bad=1; return; fi
  local tar="$DIR/piper_linux_x86_64.tar.gz"
  say "download piper_linux_x86_64.tar.gz (rhasspy/piper 2023.11.14-2)"
  download "$PIPER_URL" "$tar.part"
  if ! verify "$tar.part" "$PIPER_BYTES" "$PIPER_SHA256"; then
    say "FAILED   piper tarball: expected $PIPER_BYTES bytes / $PIPER_SHA256" >&2
    rm -f "$tar.part"; bad=1; return
  fi
  rm -rf "$DIR/piper"
  tar -xzf "$tar.part" -C "$DIR"   # the archive holds a top-level piper/ directory
  rm -f "$tar.part"
  if [ "${KEEP_FULL_PIPER:-0}" != 1 ]; then
    # Not needed to speak English or Indonesian: the Arabic diacritics model, the stand-alone
    # phonemizer CLI and the pkg-config files (about 11 MB).
    rm -rf "$DIR/piper/libtashkeel_model.ort" "$DIR/piper/piper_phonemize" "$DIR/piper/pkgconfig"
  fi
  if piper_works; then say "ok       piper/piper (extracted, runs)"; else say "FAILED   piper/piper does not run" >&2; bad=1; fi
}

mkdir -p "$DIR"
for row in "${FILES[@]}"; do
  IFS='|' read -r name url bytes sha <<<"$row"
  fetch "$name" "$url" "$bytes" "$sha"
done
[ "$WITH_PIPER" = 1 ] && fetch_piper

if [ "$bad" = 0 ]; then say "all models ready in $DIR"; else say "some files are missing or invalid" >&2; exit 1; fi

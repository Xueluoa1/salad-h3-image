#!/usr/bin/env bash
# salad-h3 entrypoint — fetch the MiniMax H3 (Sulphur 3) weights, then run ComfyUI.
#
# ============================ SHARED LAYOUT SPEC ============================
# (kept byte-for-byte in sync with the spec comments at the top of workflow.yml)
#
# Weight artifacts live in ONE GHCR repository:  ghcr.io/xueluoa1/salad-h3-weights
# One OCI artifact per weight file, artifact type:
#     application/vnd.salad.h3-weights.v1
# Tags and destinations (sizes are EXACT bytes, verified against HF LFS metadata):
#     tag "s3-w4a8"                    -> models/diffusion_models/s3_w4a8.safetensors
#                                         11433462056 bytes
#     tag "qwen3vl-32b-abliterated-gguf"
#                                      -> models/clip/MiniMax-H3-TextEncoder-Qwen3VL-32B-abliterated-11.5G_vis.gguf
#                                         12648274624 bytes
#     tag "minimax-h3-video-vae-fp16"  -> models/vae/minimax_h3_video_vae_fp16.safetensors
#                                         5207808496 bytes
#     tag "minimax-h3-audio-vae-fp32"  -> models/vae/minimax_h3_audio_vae_fp32.safetensors
#                                         605254808 bytes
# Each artifact's layers are the file split into chunks of 3800 MiB
# (3800 * 1024 * 1024 = 3984588800 bytes; last chunk smaller), named
# part-00, part-01, ... in ascending order. oras push stores them as layers
# in push order, each layer annotated org.opencontainers.image.title=<part name>.
# This script downloads the layers sorted by that title (fallback: manifest
# order), verifies every blob's sha256 against its manifest digest, then
# concatenates the parts in order and verifies the total byte size.
# The manifest's config blob is ignored.
# If the GHCR path fails for a file, the same file is downloaded directly
# from Hugging Face (URLs from setup.sh) as a fallback.
# ============================================================================

set -uo pipefail

CU=/root/minimax-h3/ComfyUI
PY=/root/minimax-h3/venv/bin/python
REG_REPO="xueluoa1/salad-h3-weights"

log() { echo "[entrypoint] $*"; }
size_of() { stat -c%s "$1" 2>/dev/null || echo 0; }

# fetch_file_ghcr <tag> <expected_bytes> <dest>
fetch_file_ghcr() {
  local tag="$1" expected="$2" dest="$3"
  local token manifest layers tmpdir digest title part got want i=0

  token=$(curl -fsSL --retry 3 \
            "https://ghcr.io/token?service=ghcr.io&scope=repository:${REG_REPO}:pull" \
          | "$PY" -c 'import sys, json; print(json.load(sys.stdin).get("token", ""))') || return 1
  [ -n "$token" ] || return 1

  manifest=$(curl -fsSL --retry 3 \
               -H "Authorization: Bearer $token" \
               -H "Accept: application/vnd.oci.image.manifest.v1+json" \
               "https://ghcr.io/v2/${REG_REPO}/manifests/${tag}") || return 1

  # Print "<digest>\t<title>" per layer, sorted by title when titles exist.
  layers=$(printf '%s' "$manifest" | "$PY" -c '
import sys, json
m = json.load(sys.stdin)
layers = m.get("layers", [])
def title(l):
    return l.get("annotations", {}).get("org.opencontainers.image.title", "")
if layers and all(title(l) for l in layers):
    layers = sorted(layers, key=title)
for l in layers:
    print(l["digest"] + "\t" + title(l))
') || return 1
  [ -n "$layers" ] || return 1

  tmpdir=$(mktemp -d)
  # Download all chunks of this file in parallel (single-stream GHCR from a
  # residential node measured only ~13 MB/s; chunks are independent blobs).
  local digests=() titles=()
  while IFS=$'\t' read -r digest title; do
    digests+=("$digest"); titles+=("$title")
  done <<< "$layers"
  local n=${#digests[@]}
  local pids=()
  for ((i = 0; i < n; i++)); do
    # NOTE: curl does not forward the Authorization header on the cross-host
    # redirect GHCR issues for blob downloads — that is expected; the
    # redirect target is a pre-signed URL.
    curl -fsSL --retry 3 -H "Authorization: Bearer $token" \
         -o "$tmpdir/part-$i" "https://ghcr.io/v2/${REG_REPO}/blobs/${digests[$i]}" &
    pids+=($!)
  done
  local fail=0 p
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  if [ "$fail" != 0 ]; then
    log "chunk download failed: $tag"
    rm -rf "$tmpdir"; return 1
  fi
  : > "$dest.tmp"
  for ((i = 0; i < n; i++)); do
    part="$tmpdir/part-$i"
    want="${digests[$i]#sha256:}"
    got=$(sha256sum "$part" | awk '{print $1}')
    if [ "$got" != "$want" ]; then
      log "sha256 mismatch: $tag layer $i (${titles[$i]})"
      rm -rf "$tmpdir"; return 1
    fi
    cat "$part" >> "$dest.tmp"
    rm -f "$part"
  done
  rm -rf "$tmpdir"

  if [ "$(size_of "$dest.tmp")" != "$expected" ]; then
    log "size mismatch after assembly: $tag"
    return 1
  fi
  mv "$dest.tmp" "$dest"
}

# fetch_file_hf <url> <expected_bytes> <dest>
fetch_file_hf() {
  local url="$1" expected="$2" dest="$3"
  curl -fL -C - --retry 5 -o "$dest.tmp" "$url" || return 1
  [ "$(size_of "$dest.tmp")" = "$expected" ] || return 1
  mv "$dest.tmp" "$dest"
}

# ensure_file <dest> <expected_bytes> <ghcr_tag> <hf_url>
ensure_file() {
  local dest="$1" expected="$2" tag="$3" hf="$4"
  if [ "$(size_of "$dest")" = "$expected" ]; then
    log "present, verified size: $dest"
    return 0
  fi
  mkdir -p "$(dirname "$dest")"
  log "fetching $(basename "$dest") from GHCR (tag: $tag)..."
  if fetch_file_ghcr "$tag" "$expected" "$dest"; then
    log "GHCR OK: $dest"
    return 0
  fi
  log "GHCR failed for $tag — falling back to Hugging Face"
  rm -f "$dest.tmp"
  if fetch_file_hf "$hf" "$expected" "$dest"; then
    log "HF OK: $dest"
    return 0
  fi
  log "ERROR: could not obtain $dest"
  return 1
}

ensure_file "$CU/models/diffusion_models/s3_w4a8.safetensors" 11433462056 "s3-w4a8" \
  "https://huggingface.co/SulphurAI/Sulphur-3/resolve/main/quantized/s3_w4a8.safetensors" || exit 1

ensure_file "$CU/models/clip/MiniMax-H3-TextEncoder-Qwen3VL-32B-abliterated-11.5G_vis.gguf" 12648274624 "qwen3vl-32b-abliterated-gguf" \
  "https://huggingface.co/pottokao/MiniMax-H3-TextEncoder-16GB-abliterated-GGUF/resolve/main/MiniMax-H3-TextEncoder-Qwen3VL-32B-abliterated-11.5G_vis.gguf" || exit 1

ensure_file "$CU/models/vae/minimax_h3_video_vae_fp16.safetensors" 5207808496 "minimax-h3-video-vae-fp16" \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors" || exit 1

ensure_file "$CU/models/vae/minimax_h3_audio_vae_fp32.safetensors" 605254808 "minimax-h3-audio-vae-fp32" \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors" || exit 1

log "all weights in place — starting ComfyUI on [::]:8188 (dual-stack; Salad gateway requires IPv6)"
cd "$CU"
exec "$PY" main.py --listen :: --port 8188 "$@"

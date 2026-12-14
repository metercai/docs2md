#!/usr/bin/env bash
# fetch-models.sh — download the EXTERNAL models docs2md needs.
#
# The Indra L1 weights are EMBEDDED in the binary (not fetched here). This
# script fetches only the pieces that are deliberately external:
#
#   1. the PP-DocLayout model (optional --blocks relabel; ~130MB, over
#      GitHub's 100MB single-file limit, so it is not in the repo)
#   2. optional L2 VLM GGUF (PaddleOCR-VL) for the llama-server wrapper
#
# Everything is written under ./models by default.

set -euo pipefail

DEST="${DOCS2MD_MODELS_DIR:-models}"
mkdir -p "$DEST/DocOCR" "$DEST"

echo "== [1/2] PP-DocLayout (optional --blocks relabel) =="
LAYOUT="$DEST/DocOCR/pp_doclayout_plus_l.onnx"
if [ -f "$LAYOUT" ]; then
  echo "  already present: $LAYOUT"
else
  echo "  downloading (this is a ~130MB file)..."
  # rusto-rs ships this under models/DocOCR; the canonical copy is in the
  # local rusto-rs working tree if present, otherwise ModelScope.
  if [ -f /home/ubuntu/rusto-rs/models/DocOCR/pp_doclayout_plus_l.onnx ]; then
    cp /home/ubuntu/rusto-rs/models/DocOCR/pp_doclayout_plus_l.onnx "$LAYOUT"
  else
    curl -fL --progress-bar \
      -o "$LAYOUT" \
      "https://www.modelscope.cn/api/v1/models/RapidAI/RapidOCR/repo?Revision=master&FilePath=onnx%2FPP-DocLayout%2Fpp_doclayout_plus_l.onnx"
  fi
fi
echo "  => $LAYOUT"

echo "== [2/2] optional L2 VLM (PaddleOCR-VL GGUF) =="
if [ -n "${L2_GGUF_DIR:-}" ]; then
  echo "  L2_GGUF_DIR=$L2_GGUF_DIR (point [l2] at a llama-server serving it)"
fi
# The PaddleOCR-VL GGUF + mmproj are large (~1GB) and are NOT auto-downloaded.
# Build/obtain them and place them under $DEST:
#   $DEST/PaddleOCR-VL-1.6.gguf
#   $DEST/PaddleOCR-VL-1.6-mmproj.gguf
# then start the L2 service — l2d is config-file based with all-defaulted
# parameters, so with the models in ./models (the default layout) a bare
# invocation works with no config:
#   docs2md-l2d
# otherwise write a config (see services/docs2md-l2d/l2d.example.toml):
#   docs2md-l2d --config ./docs2md-l2d.toml
# then set [l2] base_url = "http://127.0.0.1:8080" in docs2md.toml.

echo ""
echo "Done. Example [l1] layout config:"
echo "  [l1]"
echo "  layout_model = \"$LAYOUT\""

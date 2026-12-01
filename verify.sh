#!/usr/bin/env bash
# End-to-end verification for nbfnet-low-vram-reproduction.
#
# Downloads the released epoch-11 checkpoint (if not already present), evaluates
# it on the FB15k-237 test split with the audited harness (per-query rank
# capture + aggregation, bit-exact on the reference setup), and compares the
# result against the published test MRR 0.417785.
#
# Prerequisites (see README "Quick start"):
#   - python with torch 2.5.1+cu121 and a patched torchdrug 0.2.1
#     (patches/0002..0004 applied)
#   - FB15k-237 in ~/datasets/knowledge_graphs (the official NBFNet download
#     path), or set FB15K237_DIR
#   - optionally set NBFNET_REPO if your checkout lives elsewhere
#
# Usage:  bash verify.sh [path/to/checkpoint.pth]
set -euo pipefail

EXPECTED="0.41778475"
TOL="0.002"
ROOT="$(cd "$(dirname "$0")" && pwd)"
NBFNET_REPO="${NBFNET_REPO:-$ROOT/NBFNet-official}"
DATA_DIR="${FB15K237_DIR:-$HOME/datasets/knowledge_graphs}"
CKPT="${1:-$ROOT/model_epoch_11.pth}"

echo "[verify] repo:        $ROOT"
echo "[verify] NBFNET_REPO: $NBFNET_REPO"
echo "[verify] data dir:    $DATA_DIR"

for f in fb15k237_train.txt fb15k237_valid.txt fb15k237_test.txt; do
  if [ ! -f "$DATA_DIR/$f" ]; then
    echo "[verify] missing $DATA_DIR/$f" >&2
    echo "[verify] set FB15K237_DIR to the dataset directory (see README §② 数据)" >&2
    exit 1
  fi
done

if [ ! -f "$CKPT" ]; then
  URL="https://github.com/cycle-in/nbfnet-low-vram-reproduction/releases/download/v1.0.0/model_epoch_11__20261126-174607__fc3142c3bdb6f05a.pth"
  echo "[verify] downloading the released epoch-11 checkpoint (~51 MB) ..."
  if command -v curl >/dev/null 2>&1; then
    curl -L --fail -o "$CKPT" "$URL"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$CKPT" "$URL"
  else
    echo "[verify] need curl or wget to download the checkpoint" >&2
    exit 1
  fi
fi

OUT="$(mktemp)"
trap 'rm -f "$OUT"' EXIT

python "$ROOT/gnn-lab/eval_audit.py" \
  --config "$NBFNET_REPO/config/knowledge_graph/fb15k237_b16g4.yaml" \
  --ckpt "$CKPT" --split test --out "$OUT"

MRR="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["aggregate"]["mrr"])' "$OUT")"
echo "[verify] reproduced test MRR: $MRR   (published: 0.417785)"

python - "$MRR" <<'EOF'
import sys
mrr = float(sys.argv[1])
expected, tol = 0.41778475, 0.002
if abs(mrr - expected) <= tol:
    print("[verify] PASS  |diff| = %.8f <= %.3f" % (abs(mrr - expected), tol))
else:
    print("[verify] FAIL  |diff| = %.8f > %.3f" % (abs(mrr - expected), tol))
    sys.exit(1)
EOF

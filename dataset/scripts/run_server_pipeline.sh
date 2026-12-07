#!/usr/bin/env bash
# Dataset generation: download ABC chunk(s) -> build moments/occupancy -> splits. Resumable.
#   CHUNKS=0 DEVICE=cuda WORKERS=4 bash dataset/scripts/run_server_pipeline.sh
# Multi-GPU: one shard per GPU (SHARD=g NUM_SHARDS=n SKIP_SPLITS=1), then make_splits.py once.
set -euo pipefail

CHUNKS=${CHUNKS:-0}
RAW=${RAW:-data/raw/abc}
OUT=${OUT:-data/processed/abc}
METHOD=${METHOD:-exact}
DEVICE=${DEVICE:-cuda}
FLOAT32=${FLOAT32:-1}
ORDER=${ORDER:-63}
INPUT_ORDER=${INPUT_ORDER:-63}
MAX_FACES=${MAX_FACES:-20000}
MAX_OVERLAP=${MAX_OVERLAP:-1e-4}
N_SURFACE=${N_SURFACE:-100000}
WORKERS=${WORKERS:-1}
MOMENT_CHUNK_POINTS=${MOMENT_CHUNK_POINTS:-65536}
SHARD=${SHARD:-0}
NUM_SHARDS=${NUM_SHARDS:-1}
N_SHAPES=${N_SHAPES:-6000}
SPLIT=${SPLIT:-"4500 750 750"}
KEEP_ARCHIVE=${KEEP_ARCHIVE:-0}
KEEP_RAW=${KEEP_RAW:-1}
SKIP_SPLITS=${SKIP_SPLITS:-0}
PYTHON=${PYTHON:-python3}

if [ ! -x .venv/bin/python ]; then
  "$PYTHON" -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
  if [ "$DEVICE" != "cpu" ]; then .venv/bin/pip install torch; fi
fi
PY=.venv/bin/python

F32_FLAG=""; [ "$FLOAT32" = "1" ] && F32_FLAG="--float32"
DEL_FLAG=""; [ "$KEEP_ARCHIVE" = "0" ] && DEL_FLAG="--delete_archive"

CHUNK_IDS=$($PY - "$CHUNKS" <<'EOF'
import sys
sys.path.insert(0, "dataset/scripts")
from download_abc import parse_chunks
print(" ".join(map(str, parse_chunks(sys.argv[1], 100))))
EOF
)

for c in $CHUNK_IDS; do
  name=$(printf "abc_%04d_obj_v00" "$c")
  if [ "$SHARD" = "0" ]; then
    $PY dataset/scripts/download_abc.py --chunks "$c" --root "$RAW" --extract $DEL_FLAG
  else
    while [ ! -f "$RAW/$name/.extracted" ]; do sleep 60; done
  fi
  $PY dataset/scripts/build_dataset.py --src "$RAW/$name" --out "$OUT" \
      --method "$METHOD" --device "$DEVICE" $F32_FLAG \
      --order "$ORDER" --input_order "$INPUT_ORDER" --max_faces "$MAX_FACES" --max_overlap "$MAX_OVERLAP" \
      --moment_chunk_points "$MOMENT_CHUNK_POINTS" \
      --n_surface "$N_SURFACE" --workers "$WORKERS" \
      --shard "$SHARD" --num_shards "$NUM_SHARDS"
  if [ "$KEEP_RAW" = "0" ] && [ "$NUM_SHARDS" = "1" ]; then
    rm -rf "${RAW:?}/$name"
  fi
done

if [ "$SKIP_SPLITS" = "0" ]; then
  # shellcheck disable=SC2086
  $PY dataset/scripts/make_splits.py --out "$OUT" --n_shapes "$N_SHAPES" --split $SPLIT
fi

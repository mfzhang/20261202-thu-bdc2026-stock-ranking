#!/bin/bash
# THU-BDC2026 train entry
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "========================================"
echo "  THU-BDC2026 Model Training"
echo "========================================"

PYTHON_BIN=$(command -v python3 || command -v python)
if [ -z "$PYTHON_BIN" ]; then
    echo "ERROR: python not found" >&2
    exit 1
fi

echo "Python: $($PYTHON_BIN --version 2>&1)"
echo "Workdir: $(pwd)"
echo ""

# Own data is stored in non-mount dir /app/model/data (not in /app/data which gets overwritten)
DATA_TRAIN="model/data/train.csv"
if [ ! -f "$DATA_TRAIN" ]; then
    echo "ERROR: train CSV not found at $DATA_TRAIN" >&2
    exit 1
fi

echo "Start training..."
echo "----------------------------------------"
$PYTHON_BIN code/src/train.py "$@"
TRAIN_EXIT=$?

echo "----------------------------------------"
if [ $TRAIN_EXIT -eq 0 ]; then
    echo "Training finished OK"
    echo ""
    echo "Model artifacts:"
    ls -lh model/60_158+39/ 2>/dev/null || echo "  (model output dir not found)"
else
    echo "Training FAILED (exit=$TRAIN_EXIT)" >&2
    exit $TRAIN_EXIT
fi

echo "========================================"

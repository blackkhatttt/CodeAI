#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail
# Run inside Ubuntu started with proot-distro, from the CodeAI repository.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DATASET="${1:-data/train.example.jsonl}"
EPOCHS="${2:-2}"
BATCH_SIZE="${3:-1}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Instala Python 3 en Ubuntu: apt update && apt install -y python3 python3-venv python3-pip git"
  exit 1
fi
if ! "$PYTHON_BIN" -c "import torch" >/dev/null 2>&1; then
  echo "PyTorch no está disponible en este entorno."
  echo "Instala una wheel compatible con tu Ubuntu/arquitectura ARM64 siguiendo las instrucciones oficiales de PyTorch."
  echo "No se recomienda compilar PyTorch completo en el teléfono."
  exit 1
fi
if [ ! -f "$DATASET" ]; then
  echo "No existe el dataset: $DATASET"
  exit 1
fi
mkdir -p models
"$PYTHON_BIN" -m ai_core.train \
  --data "$DATASET" \
  --out models/codeai-termux.pt \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --max-seq-len 64 \
  --d-model 64 \
  --layers 2 \
  --heads 2
echo "Entrenamiento finalizado: models/codeai-termux.pt"
echo "Para exportar a ONNX, instala onnx y ejecuta:"
echo "python3 -m ai_core.export_onnx --checkpoint models/codeai-termux.pt --out models/codeai-termux.onnx"

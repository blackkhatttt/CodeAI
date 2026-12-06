"""Train the experimental codeAI Transformer from approved JSONL examples."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from ai_core.model import CodeAINeuralCore, ModelConfig
from ai_core.tokenizer import encode


class TextDataset(Dataset):
    def __init__(self, files, block_size):
        self.samples = []
        self.block_size = block_size
        self.record_count = 0
        self.dataset_files = []
        digest = hashlib.sha256()

        for filename in files:
            path = Path(filename)
            if not path.is_file():
                raise FileNotFoundError(f"Dataset no encontrado: {path}")
            raw = path.read_bytes()
            digest.update(path.as_posix().encode("utf-8"))
            digest.update(raw)
            self.dataset_files.append(str(path))
            for line_number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"JSONL inválido en {path}:{line_number}: {exc}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"Cada registro debe ser un objeto JSON: {path}:{line_number}")
                if row.get("approved", True) is False:
                    continue
                if "text" in row:
                    text = str(row["text"])
                elif "prompt" in row and "response" in row:
                    text = f"### Pregunta\n{row['prompt']}\n### Respuesta\n{row['response']}"
                else:
                    continue
                self.record_count += 1
                tokens = encode(text)
                for start in range(0, max(1, len(tokens) - 1), block_size):
                    chunk = tokens[start:start + block_size + 1]
                    if len(chunk) >= 3:
                        self.samples.append(chunk)

        self.sha256 = digest.hexdigest()
        if not self.samples:
            raise ValueError("No hay ejemplos válidos. Añade registros JSONL con text o prompt/response.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        chunk = self.samples[index]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        padding = self.block_size - x.numel()
        if padding > 0:
            x = torch.nn.functional.pad(x, (0, padding))
            y = torch.nn.functional.pad(y, (0, padding), value=-100)
        return x, y


def main():
    parser = argparse.ArgumentParser(description="Entrena una versión de un modelo codeAI.")
    parser.add_argument("--data", nargs="+", default=["data/train.example.jsonl"])
    parser.add_argument("--out", default="models/codeai-nova-0.1.0.pt")
    parser.add_argument("--metadata-out", default="models/codeai-model.json")
    parser.add_argument("--model-name", default="Nova")
    parser.add_argument("--model-version", default="0.1.0")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    args = parser.parse_args()

    if min(args.epochs, args.batch_size, args.max_seq_len, args.d_model, args.layers, args.heads) < 1 or args.lr <= 0:
        raise ValueError("Todos los parámetros deben ser positivos.")
    if args.d_model % args.heads != 0:
        raise ValueError("--d-model debe ser divisible por --heads.")
    if not args.model_name.strip() or not args.model_version.strip():
        raise ValueError("El nombre y la versión del modelo son obligatorios.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = TextDataset(args.data, args.max_seq_len)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    config = ModelConfig(max_seq_len=args.max_seq_len, d_model=args.d_model,
                         n_layers=args.layers, n_heads=args.heads)
    model = CodeAINeuralCore(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    epoch_losses = []

    print(f"Modelo: codeAI {args.model_name} {args.model_version}")
    print(f"Dispositivo: {device} | registros: {dataset.record_count} | bloques: {len(dataset)}")
    print(f"Dataset SHA-256: {dataset.sha256}", flush=True)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for step, (inputs, targets) in enumerate(loader, 1):
            inputs, targets = inputs.to(device), targets.to(device)
            _, loss = model(inputs, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            if step % 10 == 0 or step == len(loader):
                print(f"Época {epoch + 1}/{args.epochs} | lote {step}/{len(loader)} | loss {total_loss / step:.4f}", flush=True)
        epoch_losses.append(total_loss / max(1, len(loader)))

    run_id = os.environ.get("GITHUB_RUN_ID", "local")
    run_number = os.environ.get("GITHUB_RUN_NUMBER", "local")
    commit = os.environ.get("GITHUB_SHA", "unknown")
    metadata = {
        "product": "codeAI",
        "model_name": args.model_name,
        "model_id": f"codeai-{args.model_name.lower()}",
        "version": args.model_version,
        "release": f"codeai-{args.model_name.lower()}-v{args.model_version}",
        "architecture": "codeAI Transformer",
        "architecture_type": "decoder-only-causal-transformer",
        "format": ["PyTorch", "ONNX"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "training": {
            "run_id": run_id,
            "run_number": run_number,
            "git_commit": commit,
            "dataset_files": dataset.dataset_files,
            "dataset_sha256": dataset.sha256,
            "records": dataset.record_count,
            "training_blocks": len(dataset),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "device": device,
            "epoch_average_losses": epoch_losses,
        },
        "model_config": config.to_dict(),
        "tokenizer": {"name": "UTF-8 byte-level", "bos": 1, "eos": 2, "byte_offset": 3, "vocab_size": 259},
        "status": "experimental",
        "limitations": "Experimental checkpoint; training loss is not a measure of general assistant quality. Evaluate before release."
    }

    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "config": config.to_dict(),
        "state_dict": model.cpu().state_dict(),
        "metadata": metadata,
    }
    torch.save(checkpoint, destination)

    metadata_path = Path(args.metadata_out)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
    print(f"Checkpoint guardado: {destination.resolve()}")
    print(f"Manifiesto guardado: {metadata_path.resolve()}")
    print("Nota: prototipo experimental; la calidad depende de datos, escala y evaluación.")


if __name__ == "__main__":
    main()

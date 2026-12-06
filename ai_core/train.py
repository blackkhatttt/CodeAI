"""Train codeAI's own causal Transformer with response-only loss and held-out evaluation."""
import argparse
import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from ai_core.model import CodeAINeuralCore, ModelConfig
from ai_core.tokenizer import encode, decode


class InstructionDataset(Dataset):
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
                row = json.loads(line)
                if not isinstance(row, dict) or row.get("approved", True) is False:
                    continue
                if "prompt" in row and "response" in row:
                    prefix = f"### Pregunta\n{str(row['prompt']).strip()}\n### Respuesta\n"
                    answer = str(row["response"]).strip()
                elif "text" in row:
                    prefix, answer = "", str(row["text"]).strip()
                else:
                    raise ValueError(f"Registro sin prompt/response o text: {path}:{line_number}")
                if not answer:
                    continue
                prefix_tokens = encode(prefix, add_special_tokens=False)
                answer_tokens = encode(answer, add_special_tokens=False)
                tokens = [1] + prefix_tokens + answer_tokens + [2]
                answer_start = 1 + len(prefix_tokens)
                self.record_count += 1
                for start in range(0, len(tokens) - 1, block_size):
                    chunk = tokens[start:start + block_size + 1]
                    if len(chunk) < 2:
                        continue
                    targets = chunk[1:]
                    masked = [
                        token if (start + offset + 1) >= answer_start else -100
                        for offset, token in enumerate(targets)
                    ]
                    if any(token != -100 for token in masked):
                        self.samples.append((chunk[:-1], masked))
        self.sha256 = digest.hexdigest()
        if not self.samples:
            raise ValueError("No hay ejemplos válidos con respuestas para entrenar/evaluar.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        inputs, targets = self.samples[index]
        x = torch.tensor(inputs, dtype=torch.long)
        y = torch.tensor(targets, dtype=torch.long)
        if x.numel() < self.block_size:
            padding = self.block_size - x.numel()
            x = torch.nn.functional.pad(x, (0, padding))
            y = torch.nn.functional.pad(y, (0, padding), value=-100)
        return x, y


def evaluate(model, loader, device):
    model.eval()
    total_loss, batches = 0.0, 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            _, loss = model(inputs, targets)
            if loss is not None and torch.isfinite(loss):
                total_loss += float(loss.item())
                batches += 1
    return total_loss / max(1, batches)


def main():
    parser = argparse.ArgumentParser(description="Entrena y evalúa el Transformer propio de codeAI.")
    parser.add_argument("--data", nargs="+", default=["data/nova-v0.3.0.jsonl"])
    parser.add_argument("--eval-data", nargs="+", default=["data/nova-eval-v0.3.0.jsonl"])
    parser.add_argument("--out", default="models/codeai-nova-0.3.0.pt")
    parser.add_argument("--metadata-out", default="models/codeai-nova-0.3.0.json")
    parser.add_argument("--model-name", default="Nova")
    parser.add_argument("--model-version", default="0.3.0")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if min(args.epochs, args.batch_size, args.max_seq_len, args.d_model, args.layers, args.heads) < 1 or args.lr <= 0:
        raise ValueError("Todos los parámetros deben ser positivos.")
    if args.d_model % args.heads != 0:
        raise ValueError("--d-model debe ser divisible por --heads.")
    if not args.model_name.strip() or not args.model_version.strip():
        raise ValueError("El nombre y la versión del modelo son obligatorios.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_set = InstructionDataset(args.data, args.max_seq_len)
    train_set.block_size = args.max_seq_len
    eval_set = InstructionDataset(args.eval_data, args.max_seq_len)
    eval_set.block_size = args.max_seq_len
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, generator=generator)
    eval_loader = DataLoader(eval_set, batch_size=args.batch_size, shuffle=False)
    config = ModelConfig(max_seq_len=args.max_seq_len, d_model=args.d_model,
                         n_layers=args.layers, n_heads=args.heads)
    model = CodeAINeuralCore(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    epoch_losses, eval_losses = [], []

    print(f"Modelo: codeAI {args.model_name} {args.model_version}")
    print(f"Dispositivo: {device} | train: {train_set.record_count} registros/{len(train_set)} bloques")
    print(f"Evaluación independiente: {eval_set.record_count} registros/{len(eval_set)} bloques")
    print(f"Épocas: {args.epochs} | batch: {args.batch_size} | contexto: {args.max_seq_len}")
    print(f"Train SHA-256: {train_set.sha256} | Eval SHA-256: {eval_set.sha256}", flush=True)

    for epoch in range(args.epochs):
        model.train()
        total_loss, batches = 0.0, 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            _, loss = model(inputs, targets)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("La pérdida de entrenamiento no es finita.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            batches += 1
        average_loss = total_loss / max(1, batches)
        validation_loss = evaluate(model, eval_loader, device)
        epoch_losses.append(average_loss)
        eval_losses.append(validation_loss)
        print(f"Época {epoch + 1}/{args.epochs} | train_loss={average_loss:.4f} | eval_loss={validation_loss:.4f}", flush=True)

    model.eval()
    probe_prefix = "### Pregunta\n¿Qué es una variable en Python?\n### Respuesta\n"
    # Match Android: BOS + prompt bytes. Do not append EOS to the prompt.
    probe_tokens = [1] + encode(probe_prefix, add_special_tokens=False)
    if len(probe_tokens) >= args.max_seq_len:
        raise RuntimeError("El prompt de prueba excede el contexto del modelo.")
    probe = torch.tensor([probe_tokens], dtype=torch.long, device=device)
    with torch.no_grad():
        generated = model.generate(probe, max_new_tokens=80, temperature=0.7, top_k=20)
    generated_text = decode(generated[0, probe.shape[1]:].cpu().tolist()).strip()
    if not generated_text:
        raise RuntimeError(
            "Prueba de generación fallida: el modelo no produjo texto. "
            "No se guardará ni publicará este checkpoint."
        )
    if "\ufffd" in generated_text or sum(ch.isprintable() for ch in generated_text) < max(1, len(generated_text) // 2):
        raise RuntimeError("Prueba de generación fallida: salida UTF-8/control no válida.")
    metadata = {
        "product": "codeAI", "model_name": args.model_name,
        "model_id": f"codeai-{args.model_name.lower()}", "version": args.model_version,
        "release": f"codeai-{args.model_name.lower()}-v{args.model_version}",
        "architecture": "codeAI Transformer", "architecture_type": "decoder-only-causal-transformer",
        "format": ["PyTorch", "ONNX"], "created_at": datetime.now(timezone.utc).isoformat(),
        "training": {
            "run_id": os.environ.get("GITHUB_RUN_ID", "local"),
            "git_commit": os.environ.get("GITHUB_SHA", "unknown"),
            "dataset_files": train_set.dataset_files, "dataset_sha256": train_set.sha256,
            "records": train_set.record_count, "training_blocks": len(train_set),
            "eval_files": eval_set.dataset_files, "eval_sha256": eval_set.sha256,
            "eval_records": eval_set.record_count, "eval_blocks": len(eval_set),
            "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.lr,
            "seed": args.seed, "device": device,
            "epoch_average_losses": epoch_losses, "epoch_eval_losses": eval_losses,
            "generation_probe": generated_text[:240],
        },
        "model_config": config.to_dict(),
        "tokenizer": {"name": "UTF-8 byte-level", "bos": 1, "eos": 2, "byte_offset": 3, "vocab_size": 259},
        "status": "experimental",
        "limitations": "Modelo pequeño entrenado desde cero. La pérdida de evaluación no demuestra competencia; revisar tareas y generaciones antes de uso general."
    }
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config.to_dict(), "state_dict": model.cpu().state_dict(), "metadata": metadata}, destination)
    metadata_path = Path(args.metadata_out)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Prueba de generación: {generated_text[:240]!r}")
    print(f"Checkpoint guardado: {destination.resolve()}")
    print(f"Manifiesto guardado: {metadata_path.resolve()}")


if __name__ == "__main__":
    main()

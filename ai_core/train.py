"""Train UniCodeAI's decoder-only Transformer with a model-specific byte-BPE tokenizer."""
import argparse
import copy
import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from ai_core.model import CodeAINeuralCore, ModelConfig
from ai_core.tokenizer import BPETokenizer


def read_records(files):
    records = []
    digest = hashlib.sha256()
    file_names = []
    for filename in files:
        path = Path(filename)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset no encontrado: {path}")
        raw = path.read_bytes()
        digest.update(path.as_posix().encode("utf-8"))
        digest.update(raw)
        file_names.append(str(path))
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
            if answer:
                records.append((prefix, answer))
    if not records:
        raise ValueError("No hay registros válidos en el dataset.")
    return records, digest.hexdigest(), file_names


class InstructionDataset(Dataset):
    def __init__(self, records, block_size, tokenizer):
        self.samples = []
        self.block_size = block_size
        self.record_count = len(records)
        for prefix, answer in records:
            prefix_tokens = tokenizer.encode(prefix, add_special_tokens=False)
            answer_tokens = tokenizer.encode(answer, add_special_tokens=False)
            tokens = [1] + prefix_tokens + answer_tokens + [2]
            answer_start = 1 + len(prefix_tokens)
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
        if not self.samples:
            raise ValueError("No hay bloques válidos con respuestas para entrenar/evaluar.")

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
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            _, loss = model(inputs, targets)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("La pérdida de evaluación no es finita.")
            valid_tokens = int((targets != -100).sum().item())
            total_loss += float(loss.item()) * valid_tokens
            total_tokens += valid_tokens
    return total_loss / max(1, total_tokens)


def main():
    parser = argparse.ArgumentParser(description="Entrena el Transformer propio de UniCodeAI con BPE.")
    parser.add_argument("--data", nargs="+", default=["data/nova-v0.4.0.jsonl"])
    parser.add_argument("--eval-data", nargs="+", default=["data/nova-eval-v0.4.0.jsonl"])
    parser.add_argument("--out", default="models/codeai-nova-0.4.0.pt")
    parser.add_argument("--metadata-out", default="models/codeai-nova-0.4.0.json")
    parser.add_argument("--tokenizer-out", default="models/codeai-nova-0.4.0.tokenizer.json")
    parser.add_argument("--model-name", default="Nova")
    parser.add_argument("--model-version", default="0.4.0")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--vocab-size", type=int, default=768)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if min(args.epochs, args.batch_size, args.max_seq_len, args.vocab_size, args.d_model, args.layers, args.heads) < 1 or args.lr <= 0:
        raise ValueError("Todos los parámetros deben ser positivos.")
    if args.vocab_size < 259:
        raise ValueError("--vocab-size no puede ser menor que 259.")
    if args.d_model % args.heads != 0:
        raise ValueError("--d-model debe ser divisible por --heads.")
    if not args.model_name.strip() or not args.model_version.strip():
        raise ValueError("El nombre y la versión del modelo son obligatorios.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_records, train_digest, train_files = read_records(args.data)
    eval_records, eval_digest, eval_files = read_records(args.eval_data)
    tokenizer_corpus = [text for pair in train_records for text in pair]
    tokenizer = BPETokenizer.train(tokenizer_corpus, target_vocab_size=args.vocab_size)
    for sample in tokenizer_corpus[:100]:
        if tokenizer.decode(tokenizer.encode(sample, add_special_tokens=False)) != sample:
            raise RuntimeError("Falló la prueba de ida y vuelta del tokenizer BPE.")
    train_set = InstructionDataset(train_records, args.max_seq_len, tokenizer)
    eval_set = InstructionDataset(eval_records, args.max_seq_len, tokenizer)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, generator=generator)
    eval_loader = DataLoader(eval_set, batch_size=args.batch_size, shuffle=False)

    config = ModelConfig(vocab_size=tokenizer.vocab_size, max_seq_len=args.max_seq_len,
                         d_model=args.d_model, n_layers=args.layers, n_heads=args.heads)
    model = CodeAINeuralCore(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    epoch_losses, eval_losses = [], []
    best_eval_loss = float('inf')
    best_epoch = 0
    best_state = None

    print(f"Modelo: UniCodeAI {args.model_name} {args.model_version}")
    print(f"Tokenizer: byte-BPE | vocab={tokenizer.vocab_size} | merges={len(tokenizer.merges)}")
    print(f"Dispositivo: {device} | train: {len(train_records)} registros/{len(train_set)} bloques")
    print(f"Evaluación independiente: {len(eval_records)} registros/{len(eval_set)} bloques")
    print(f"Épocas: {args.epochs} | batch: {args.batch_size} | contexto: {args.max_seq_len}")
    print(f"Train SHA-256: {train_digest} | Eval SHA-256: {eval_digest}", flush=True)

    for epoch in range(args.epochs):
        model.train()
        total_loss, total_tokens = 0.0, 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            _, loss = model(inputs, targets)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("La pérdida de entrenamiento no es finita.")
            valid_tokens = int((targets != -100).sum().item())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * valid_tokens
            total_tokens += valid_tokens
        average_loss = total_loss / max(1, total_tokens)
        validation_loss = evaluate(model, eval_loader, device)
        epoch_losses.append(average_loss)
        eval_losses.append(validation_loss)
        if validation_loss < best_eval_loss:
            best_eval_loss = validation_loss
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
        print(f"Época {epoch + 1}/{args.epochs} | train_loss={average_loss:.4f} | eval_loss={validation_loss:.4f} | mejor={best_eval_loss:.4f}", flush=True)

    if best_state is None:
        raise RuntimeError("No se obtuvo un checkpoint válido durante la evaluación.")
    model.load_state_dict(best_state)
    print(f"Se restaura el checkpoint de la época {best_epoch} (eval_loss={best_eval_loss:.4f}).", flush=True)

    probe_prefix = "### Pregunta\n¿Qué es una variable en Python?\n### Respuesta\n"
    probe_tokens = [1] + tokenizer.encode(probe_prefix, add_special_tokens=False)
    if len(probe_tokens) >= args.max_seq_len:
        raise RuntimeError("El prompt de prueba excede el contexto del modelo.")
    probe = torch.tensor([probe_tokens], dtype=torch.long, device=device)
    with torch.no_grad():
        generated = model.generate(probe, max_new_tokens=96, temperature=0.8, top_k=20)
    generated_text = tokenizer.decode(generated[0, probe.shape[1]:].cpu().tolist()).strip()
    if not generated_text or "\ufffd" in generated_text:
        raise RuntimeError("Prueba BPE fallida: la generación está vacía o contiene UTF-8 inválido.")
    print(f"Prueba de generación BPE: {generated_text[:240]!r}")

    # Human-reviewable generations from prompts held out of gradient updates.
    generation_evaluation = []
    for eval_prefix, expected_answer in eval_records[:8]:
        eval_prompt = [1] + tokenizer.encode(eval_prefix, add_special_tokens=False)
        eval_prompt = eval_prompt[-(args.max_seq_len - 1):]
        eval_tensor = torch.tensor([eval_prompt], dtype=torch.long, device=device)
        with torch.no_grad():
            eval_generated = model.generate(eval_tensor, max_new_tokens=96, temperature=0.8, top_k=1)
        actual = tokenizer.decode(eval_generated[0, eval_tensor.shape[1]:].cpu().tolist()).strip()
        generation_evaluation.append({
            "prompt": eval_prefix.replace("### Pregunta", "").replace("### Respuesta", "").replace(chr(10), " ").strip(),
            "expected": expected_answer[:240],
            "generated": actual[:240],
        })
        print(f"Eval generación | esperado={expected_answer[:100]!r} | generado={actual[:160]!r}", flush=True)

    tokenizer_path = Path(args.tokenizer_out)
    tokenizer.save(tokenizer_path)
    metadata = {
        "product": "UniCodeAI", "model_name": args.model_name,
        "model_id": f"unicodeai-{args.model_name.lower()}", "version": args.model_version,
        "release": f"unicodeai-{args.model_name.lower()}-v{args.model_version}",
        "architecture": "UniCodeAI Transformer", "architecture_type": "decoder-only-causal-transformer",
        "format": ["PyTorch", "ONNX"], "created_at": datetime.now(timezone.utc).isoformat(),
        "training": {
            "run_id": os.environ.get("GITHUB_RUN_ID", "local"),
            "git_commit": os.environ.get("GITHUB_SHA", "unknown"),
            "dataset_files": train_files, "dataset_sha256": train_digest,
            "records": len(train_records), "training_blocks": len(train_set),
            "eval_files": eval_files, "eval_sha256": eval_digest,
            "eval_records": len(eval_records), "eval_blocks": len(eval_set),
            "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.lr,
            "seed": args.seed, "device": device,
            "epoch_average_losses": epoch_losses, "epoch_eval_losses": eval_losses,
            "best_epoch": best_epoch, "best_eval_loss": best_eval_loss,
            "generation_probe": generated_text[:240],
            "generation_evaluation": generation_evaluation,
        },
        "model_config": config.to_dict(),
        "tokenizer": {"type": "byte_bpe", "file": tokenizer_path.name,
                      "vocab_size": tokenizer.vocab_size, "merges": len(tokenizer.merges),
                      "pad": 0, "bos": 1, "eos": 2},
        "status": "experimental",
        "limitations": "Modelo pequeño entrenado desde cero. BPE mejora la eficiencia de tokens, pero no sustituye un corpus amplio ni demuestra competencia general."
    }
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config.to_dict(), "state_dict": model.cpu().state_dict(), "metadata": metadata}, destination)
    metadata_path = Path(args.metadata_out)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Tokenizer guardado: {tokenizer_path.resolve()}")
    print(f"Checkpoint guardado: {destination.resolve()}")
    print(f"Manifiesto guardado: {metadata_path.resolve()}")


if __name__ == "__main__":
    main()

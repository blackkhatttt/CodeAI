"""Train CodeAI Neural Core from JSONL examples."""
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from ai_core.model import CodeAINeuralCore, ModelConfig
from ai_core.tokenizer import encode

class TextDataset(Dataset):
    def __init__(self, files, block_size):
        self.samples = []
        self.block_size = block_size
        for filename in files:
            path = Path(filename)
            if not path.exists():
                continue
            for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"JSONL inválido en {path}:{line_number}: {exc}") from exc
                if row.get("approved", True) is False:
                    continue
                if "text" in row:
                    text = str(row["text"])
                elif "prompt" in row and "response" in row:
                    text = f"### Pregunta\n{row['prompt']}\n### Respuesta\n{row['response']}"
                else:
                    continue
                tokens = encode(text)
                for start in range(0, max(1, len(tokens) - 1), block_size):
                    chunk = tokens[start:start + block_size + 1]
                    if len(chunk) >= 3:
                        self.samples.append(chunk)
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
    parser = argparse.ArgumentParser(description="Entrena el Transformer experimental de codeAI.")
    parser.add_argument("--data", nargs="+", default=["data/train.jsonl", "data/feedback.jsonl"])
    parser.add_argument("--out", default="models/codeai-small.pt")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.max_seq_len, args.d_model, args.layers, args.heads) < 1 or args.lr <= 0:
        raise ValueError("Todos los parámetros deben ser positivos.")
    if args.d_model % args.heads != 0:
        raise ValueError("--d-model debe ser divisible por --heads.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = TextDataset(args.data, args.max_seq_len)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    config = ModelConfig(max_seq_len=args.max_seq_len, d_model=args.d_model, n_layers=args.layers, n_heads=args.heads)
    model = CodeAINeuralCore(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(f"Dispositivo: {device} | ejemplos: {len(dataset)} | secuencia: {args.max_seq_len}")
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
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config.to_dict(), "state_dict": model.cpu().state_dict()}, destination)
    print(f"Modelo guardado en {destination.resolve()}")
    print("Nota: es un prototipo; entrenarlo no garantiza capacidades generales ni calidad de asistente.")

if __name__ == "__main__":
    main()

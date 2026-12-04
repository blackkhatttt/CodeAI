"""Train CodeAI Neural Core from JSONL examples."""
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from ai_core.model import CodeAINeuralCore, ModelConfig
from ai_core.tokenizer import encode

BLOCK_SIZE = 256

class TextDataset(Dataset):
    def __init__(self, files, block_size):
        self.samples = []
        for filename in files:
            path = Path(filename)
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("approved", True) is False:
                    continue
                if "text" in row:
                    text = row["text"]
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
        length = x.numel()
        if length < BLOCK_SIZE:
            x = torch.nn.functional.pad(x, (0, BLOCK_SIZE - length))
            y = torch.nn.functional.pad(y, (0, BLOCK_SIZE - length), value=-100)
        return x, y

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", default=["data/train.jsonl", "data/feedback.jsonl"])
    parser.add_argument("--out", default="models/codeai-small.pt")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        raise ValueError("epochs, batch-size y lr deben ser positivos")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = TextDataset(args.data, BLOCK_SIZE)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    config = ModelConfig(max_seq_len=BLOCK_SIZE)
    model = CodeAINeuralCore(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            _, loss = model(inputs, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        print(f"Época {epoch + 1}/{args.epochs} - loss: {total / len(loader):.4f}")
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config.to_dict(), "state_dict": model.cpu().state_dict()}, destination)
    print(f"Modelo guardado en {destination.resolve()}")
    print("Prototipo experimental: aprende patrones del dataset, no conocimiento general automáticamente.")

if __name__ == "__main__":
    main()

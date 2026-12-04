"""Command-line inference for a trained CodeAI checkpoint."""
import argparse
import torch
from ai_core.model import CodeAINeuralCore, ModelConfig
from ai_core.tokenizer import encode, decode

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/codeai-small.pt")
    parser.add_argument("--max-new-tokens", type=int, default=180)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.model, map_location=device, weights_only=True)
    config = ModelConfig(**checkpoint["config"])
    model = CodeAINeuralCore(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    print("codeAI Neural Core experimental. Escribe /salir para terminar.")
    while True:
        prompt = input("\nTú> ").strip()
        if prompt.lower() in {"/salir", "/exit", "/quit"}:
            break
        tokens = torch.tensor([encode(f"### Pregunta\n{prompt}\n### Respuesta\n")], device=device)
        result = model.generate(tokens, max_new_tokens=args.max_new_tokens)
        print("codeAI>", decode(result[0].tolist()[len(tokens[0]):]).strip())

if __name__ == "__main__":
    main()

"""Export a trained CodeAI checkpoint for Android ONNX Runtime."""
import argparse
from pathlib import Path
import torch
from ai_core.model import CodeAINeuralCore, ModelConfig

class ExportWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, input_ids):
        logits, _ = self.model(input_ids)
        return logits

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="models/codeai-small.pt")
    parser.add_argument("--out", default="models/codeai-small.onnx")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = ModelConfig(**checkpoint["config"])
    model = CodeAINeuralCore(config)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    wrapper = ExportWrapper(model).eval()
    sample = torch.ones((1, min(16, config.max_seq_len)), dtype=torch.long)
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper, (sample,), str(destination), input_names=["input_ids"], output_names=["logits"],
        dynamic_axes={"input_ids": {1: "sequence"}, "logits": {1: "sequence"}},
        opset_version=17, do_constant_folding=True, dynamo=False
    )
    print(f"Modelo ONNX exportado: {destination.resolve()}")
    print("Cárgalo en codeAI Chat desde AI Studio. El runtime móvil limita el contexto a 256 tokens.")

if __name__ == "__main__":
    main()

"""Export a trained UniCodeAI checkpoint with its BPE tokenizer embedded in ONNX metadata."""
import argparse
import json
from pathlib import Path

import onnx
import torch

from ai_core.model import CodeAINeuralCore, ModelConfig


TOKENIZER_METADATA_KEY = "unicodeai.tokenizer.json"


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
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer JSON. Defaults to the ONNX output name with .tokenizer.json.",
    )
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
        wrapper,
        (sample,),
        str(destination),
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {1: "sequence"}, "logits": {1: "sequence"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    tokenizer_path = Path(args.tokenizer) if args.tokenizer else destination.with_suffix(".tokenizer.json")
    if not tokenizer_path.is_file():
        raise FileNotFoundError(
            f"Tokenizer BPE no encontrado: {tokenizer_path}. "
            "No se publicará un ONNX nuevo sin su tokenizer."
        )

    tokenizer_data = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    if tokenizer_data.get("type") != "byte_bpe":
        raise ValueError("El tokenizer no es byte_bpe.")
    if int(tokenizer_data.get("vocab_size", -1)) != int(config.vocab_size):
        raise ValueError(
            f"Tokenizer/model incompatibles: tokenizer={tokenizer_data.get('vocab_size')}, "
            f"config ONNX={config.vocab_size}."
        )

    onnx_model = onnx.load(str(destination))
    onnx.checker.check_model(onnx_model)
    onnx.helper.set_model_props(
        onnx_model,
        {
            "unicodeai.product": "UniCodeAI",
            "unicodeai.tokenizer.type": "byte_bpe",
            "unicodeai.tokenizer.vocab_size": str(tokenizer_data["vocab_size"]),
            TOKENIZER_METADATA_KEY: json.dumps(
                tokenizer_data, ensure_ascii=False, separators=(",", ":")
            ),
        },
    )
    onnx.save(onnx_model, str(destination))

    # Re-open the saved file and verify that the embedded tokenizer survived serialization.
    verified = onnx.load(str(destination))
    properties = {item.key: item.value for item in verified.metadata_props}
    embedded = properties.get(TOKENIZER_METADATA_KEY)
    if not embedded:
        raise RuntimeError("No se pudo verificar el tokenizer dentro del ONNX.")
    if json.loads(embedded).get("vocab_size") != config.vocab_size:
        raise RuntimeError("El vocabulario embebido no coincide con la salida del modelo.")

    print(f"Modelo ONNX exportado y validado: {destination.resolve()}")
    print(f"Tokenizer BPE embebido: vocab={config.vocab_size} | {tokenizer_path.name}")
    print("El runtime Android puede leer el tokenizer desde los metadatos del ONNX.")
    print(f"Contexto de entrenamiento: {config.max_seq_len} tokens.")


if __name__ == "__main__":
    main()

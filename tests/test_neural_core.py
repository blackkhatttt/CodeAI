import torch

from ai_core.model import CodeAINeuralCore, ModelConfig
from ai_core.tokenizer import encode, decode


def test_tokenizer_round_trip():
    sample = "func saludar():\n    print('hola')"
    assert decode(encode(sample)) == sample


def test_model_forward_and_loss():
    config = ModelConfig(d_model=32, n_heads=4, n_layers=2, max_seq_len=16, dropout=0.0)
    model = CodeAINeuralCore(config)
    tokens = torch.randint(0, config.vocab_size, (2, 8))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 8, config.vocab_size)
    assert loss is not None and torch.isfinite(loss)


def test_model_uses_stable_initialization():
    config = ModelConfig(
        vocab_size=768, d_model=64, n_heads=4, n_layers=2, max_seq_len=16, dropout=0.0
    )
    model = CodeAINeuralCore(config)
    tokens = torch.randint(3, config.vocab_size, (2, 8))
    logits, loss = model(tokens, tokens)
    assert model.token_embedding.weight.std().item() < 0.05
    assert logits.std().item() < 1.0
    assert loss is not None and loss.item() < 8.0
    assert torch.count_nonzero(model.token_embedding.weight[0]).item() == 0
    assert model.output.weight.data_ptr() == model.token_embedding.weight.data_ptr()


def test_model_rejects_long_sequence():
    config = ModelConfig(d_model=32, n_heads=4, n_layers=1, max_seq_len=4)
    model = CodeAINeuralCore(config)
    try:
        model(torch.ones((1, 5), dtype=torch.long))
    except ValueError:
        return
    raise AssertionError("Se esperaba ValueError para una secuencia demasiado larga")

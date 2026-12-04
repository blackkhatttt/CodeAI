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

def test_model_rejects_long_sequence():
    config = ModelConfig(d_model=32, n_heads=4, n_layers=1, max_seq_len=4)
    model = CodeAINeuralCore(config)
    try:
        model(torch.ones((1, 5), dtype=torch.long))
    except ValueError:
        return
    raise AssertionError("Se esperaba ValueError para una secuencia demasiado larga")

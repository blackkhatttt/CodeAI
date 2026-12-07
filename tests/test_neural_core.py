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


def test_instruction_dataset_masks_prompt_and_trains_answer_eos():
    from ai_core.train import InstructionDataset
    from ai_core.tokenizer import BPETokenizer

    prefix = "### Pregunta\\n¿Qué es Git?\\n### Respuesta\\n"
    answer = "Git es un sistema de control de versiones."
    tokenizer = BPETokenizer.train([prefix, answer] * 3, target_vocab_size=300)
    dataset = InstructionDataset([(prefix, answer)], block_size=64, tokenizer=tokenizer)
    inputs, targets = dataset[0]

    answer_start = 1 + len(tokenizer.encode(prefix, add_special_tokens=False))
    answer_token_count = len(tokenizer.encode(answer, add_special_tokens=False))
    first_answer_target_index = answer_start - 1

    assert torch.all(targets[:first_answer_target_index] == -100)
    assert targets[first_answer_target_index].item() != -100
    assert int((targets != -100).sum().item()) == answer_token_count + 1
    assert targets[first_answer_target_index + answer_token_count].item() == 2
    assert inputs[0].item() == 1

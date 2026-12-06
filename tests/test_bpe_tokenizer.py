import json

from ai_core.tokenizer import BPETokenizer


def test_bpe_round_trip_spanish_and_code():
    samples = [
        "¿Cómo se define una función en Python?",
        "def sumar(a, b):\n    return a + b",
        "La variable contiene información útil.",
        "Vector3.ZERO y clampf(velocidad, 0.0, 1.0)",
    ]
    tokenizer = BPETokenizer.train(samples * 3, target_vocab_size=320)
    assert tokenizer.vocab_size > 259
    for sample in samples:
        encoded = tokenizer.encode(sample, add_special_tokens=False)
        assert encoded
        assert max(encoded) < tokenizer.vocab_size
        assert tokenizer.decode(encoded) == sample


def test_bpe_merges_are_valid_and_deterministic():
    corpus = ["hola mundo", "hola mundo", "hola mundo", "mundo hola"]
    first = BPETokenizer.train(corpus, target_vocab_size=300)
    second = BPETokenizer.train(corpus, target_vocab_size=300)
    assert first.merges == second.merges
    assert first.to_dict() == second.to_dict()
    for index, (left, right) in enumerate(first.merges):
        assert 0 <= left < 259 + index
        assert 0 <= right < 259 + index


def test_bpe_manifest_is_json_serializable(tmp_path):
    tokenizer = BPETokenizer.train(["código código", "código nuevo"] * 3, target_vocab_size=300)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["type"] == "byte_bpe"
    assert manifest["vocab_size"] == tokenizer.vocab_size
    assert len(manifest["merges"]) == tokenizer.vocab_size - 259

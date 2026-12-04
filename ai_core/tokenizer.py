"""A deterministic UTF-8 byte tokenizer with reserved special tokens."""
PAD = 0
BOS = 1
EOS = 2
BYTE_OFFSET = 3
VOCAB_SIZE = 259

def encode(text: str, add_special_tokens: bool = True) -> list[int]:
    values = [BYTE_OFFSET + value for value in text.encode("utf-8")]
    return ([BOS] + values + [EOS]) if add_special_tokens else values

def decode(tokens: list[int]) -> str:
    raw = bytearray()
    for token in tokens:
        if BYTE_OFFSET <= token < VOCAB_SIZE:
            raw.append(token - BYTE_OFFSET)
    return raw.decode("utf-8", errors="replace")

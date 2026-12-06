"""Deterministic byte-level BPE tokenizer shared with the Android runtime."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

PAD = 0
BOS = 1
EOS = 2
BYTE_OFFSET = 3
BASE_VOCAB_SIZE = 259
VOCAB_SIZE = BASE_VOCAB_SIZE


class BPETokenizer:
    def __init__(self, merges=None):
        self.merges = [(int(a), int(b)) for a, b in (merges or [])]
        self.token_bytes = [b"", b"", b""]
        self.token_bytes.extend(bytes([value]) for value in range(256))
        for left, right in self.merges:
            if left >= len(self.token_bytes) or right >= len(self.token_bytes):
                raise ValueError("Merge BPE referencia un token inexistente.")
            self.token_bytes.append(self.token_bytes[left] + self.token_bytes[right])
        self.vocab_size = len(self.token_bytes)
        self.merge_ranks = {pair: BASE_VOCAB_SIZE + index for index, pair in enumerate(self.merges)}

    @classmethod
    def train(cls, texts, target_vocab_size=768, min_pair_frequency=2):
        sequences = [[BYTE_OFFSET + value for value in text.encode("utf-8")] for text in texts if text]
        merges = []
        next_id = BASE_VOCAB_SIZE
        target_vocab_size = max(BASE_VOCAB_SIZE, int(target_vocab_size))
        while next_id < target_vocab_size:
            counts = Counter()
            for sequence in sequences:
                counts.update(zip(sequence, sequence[1:]))
            if not counts:
                break
            pair, frequency = min(counts.items(), key=lambda item: (-item[1], item[0]))
            if frequency < min_pair_frequency:
                break
            left, right = pair
            merged_id = next_id
            updated = []
            for sequence in sequences:
                result = []
                index = 0
                while index < len(sequence):
                    if index + 1 < len(sequence) and sequence[index] == left and sequence[index + 1] == right:
                        result.append(merged_id)
                        index += 2
                    else:
                        result.append(sequence[index])
                        index += 1
                updated.append(result)
            sequences = updated
            merges.append([left, right])
            next_id += 1
        return cls(merges)

    def encode(self, text, add_special_tokens=True):
        tokens = [BYTE_OFFSET + value for value in text.encode("utf-8")]
        for left, right in self.merges:
            merged_id = self.merge_ranks[(left, right)]
            result = []
            index = 0
            while index < len(tokens):
                if index + 1 < len(tokens) and tokens[index] == left and tokens[index + 1] == right:
                    result.append(merged_id)
                    index += 2
                else:
                    result.append(tokens[index])
                    index += 1
            tokens = result
        return ([BOS] + tokens + [EOS]) if add_special_tokens else tokens

    def decode(self, tokens):
        raw = bytearray()
        for token in tokens:
            if 3 <= int(token) < self.vocab_size:
                raw.extend(self.token_bytes[int(token)])
        return raw.decode("utf-8", errors="replace")

    def to_dict(self):
        return {
            "type": "byte_bpe",
            "version": 1,
            "pad": PAD,
            "bos": BOS,
            "eos": EOS,
            "byte_offset": BYTE_OFFSET,
            "base_vocab_size": BASE_VOCAB_SIZE,
            "vocab_size": self.vocab_size,
            "merges": self.merges,
        }

    def save(self, path):
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


# Legacy byte-level helpers remain available for old 259-token checkpoints.
def encode(text: str, add_special_tokens: bool = True) -> list[int]:
    values = [BYTE_OFFSET + value for value in text.encode("utf-8")]
    return ([BOS] + values + [EOS]) if add_special_tokens else values


def decode(tokens: list[int]) -> str:
    raw = bytearray()
    for token in tokens:
        if BYTE_OFFSET <= token < BASE_VOCAB_SIZE:
            raw.append(token - BYTE_OFFSET)
    return raw.decode("utf-8", errors="replace")

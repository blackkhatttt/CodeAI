"""Stores human-approved examples for later, explicit training runs."""
import json
from pathlib import Path

def add_feedback(prompt: str, corrected_answer: str, path: str = "data/feedback.jsonl") -> None:
    if not prompt.strip() or not corrected_answer.strip():
        raise ValueError("La pregunta y la respuesta corregida no pueden estar vacías")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    record = {"prompt": prompt, "response": corrected_answer, "approved": True}
    with target.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")

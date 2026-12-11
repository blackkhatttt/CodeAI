#!/usr/bin/env python3
"""UniCodeAI Agent: local coding agent for Termux, backed by llama.cpp server.

The model never receives an unrestricted shell. It can request a small set of
workspace-scoped tools; file writes and test commands require user approval.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

MAX_READ_BYTES = 200_000
MAX_WRITE_BYTES = 1_000_000
BLOCKED_PARTS = {".git", ".ssh", ".gnupg", ".aws", ".config"}
BLOCKED_NAMES = {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519"}
SYSTEM_PROMPT = """Eres Nova, el agente de programación de UniCodeAI. Responde en español o inglés
según el usuario. Ayuda con código real, explica brevemente tus decisiones y no inventes
resultados de herramientas.

Para usar una herramienta, responde SOLAMENTE con un objeto JSON:
{"tool":"nombre","args":{...}}
Herramientas:
- {"tool":"list_files","args":{"path":"."}}
- {"tool":"read_file","args":{"path":"ruta/archivo"}}
- {"tool":"search_text","args":{"query":"texto","path":"."}}
- {"tool":"write_file","args":{"path":"ruta/archivo","content":"contenido completo"}}
- {"tool":"run_check","args":{"check":"compileall|pytest|unittest|git_status|diff_check"}}
Para responder al usuario sin herramienta, responde texto normal.
Una sola herramienta por turno. No solicites comandos shell arbitrarios. Usa rutas relativas
a la raíz del proyecto. Lee los archivos relevantes antes de proponer cambios. No escribas
archivos de secretos, configuración privada ni dentro de .git. Nunca afirmes que ejecutaste
una prueba si no recibiste su resultado. Si una herramienta falla, explica el error.
"""

def safe_path(root: Path, raw: str) -> Path:
    candidate = (root / raw).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        raise ValueError("La ruta sale de la carpeta de proyecto.")
    rel = candidate.relative_to(root)
    if any(part in BLOCKED_PARTS for part in rel.parts) or candidate.name in BLOCKED_NAMES:
        raise ValueError("Ruta protegida: no se permite acceder a secretos ni metadatos privados.")
    return candidate

def list_files(root: Path, raw: str = ".") -> str:
    base = safe_path(root, raw)
    if not base.is_dir():
        raise ValueError("La ruta no es una carpeta.")
    found = []
    for item in sorted(base.rglob("*")):
        rel = item.relative_to(root)
        if any(p in BLOCKED_PARTS or p.startswith(".") for p in rel.parts):
            continue
        if len(found) >= 250:
            found.append("… (límite de 250 entradas)")
            break
        found.append(("[D] " if item.is_dir() else "[F] ") + rel.as_posix())
    return "\n".join(found) if found else "(carpeta vacía)"

def read_file(root: Path, raw: str) -> str:
    path = safe_path(root, raw)
    if not path.is_file():
        raise ValueError("El archivo no existe.")
    if path.stat().st_size > MAX_READ_BYTES:
        raise ValueError(f"Archivo demasiado grande (límite {MAX_READ_BYTES} bytes).")
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ValueError("El archivo no es texto UTF-8; no se leerá como texto.")

def search_text(root: Path, query: str, raw: str = ".") -> str:
    if not query:
        raise ValueError("La búsqueda no puede estar vacía.")
    base = safe_path(root, raw)
    matches, scanned = [], 0
    files = [base] if base.is_file() else base.rglob("*")
    for path in files:
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(p in BLOCKED_PARTS or p.startswith(".") for p in rel.parts):
            continue
        if path.stat().st_size > MAX_READ_BYTES:
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        scanned += 1
        for number, line in enumerate(lines, 1):
            if query.casefold() in line.casefold():
                matches.append(f"{rel}:{number}: {line[:300]}")
                if len(matches) >= 80:
                    return "\n".join(matches) + "\n… (límite de 80 coincidencias)"
    return "\n".join(matches) if matches else f"Sin coincidencias. Archivos revisados: {scanned}."

def write_file(root: Path, raw: str, content: str) -> str:
    path = safe_path(root, raw)
    if len(content.encode("utf-8")) > MAX_WRITE_BYTES:
        raise ValueError(f"Contenido demasiado grande (límite {MAX_WRITE_BYTES} bytes).")
    if not path.parent.exists():
        raise ValueError("La carpeta destino no existe; no se crearán carpetas automáticamente.")
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    diff = list(difflib.unified_diff(
        old.splitlines(True), content.splitlines(True),
        fromfile=f"a/{path.relative_to(root)}", tofile=f"b/{path.relative_to(root)}"
    ))
    preview = "".join(diff) or "(sin cambios)"
    print("\n--- CAMBIO PROPUESTO ---")
    print(preview[:12000])
    if len(preview) > 12000:
        print("… (vista previa truncada)")
    answer = input(f"\n¿Aplicar cambios en {path.relative_to(root)}? Escribe APLICAR: ").strip()
    if answer != "APLICAR":
        return "Cambio cancelado por el usuario."
    path.write_text(content, encoding="utf-8")
    return f"Archivo actualizado: {path.relative_to(root)}"

def run_check(root: Path, check: str) -> str:
    import subprocess
    checks = {
        "compileall": [sys.executable, "-m", "compileall", "-q", "."],
        "pytest": [sys.executable, "-m", "pytest", "-q"],
        "unittest": [sys.executable, "-m", "unittest", "discover", "-v"],
        "git_status": ["git", "status", "--short"],
        "diff_check": ["git", "diff", "--check"],
    }
    argv = checks.get(check)
    if argv is None:
        raise ValueError("Comprobación no permitida.")
    print("Comando:", " ".join(argv))
    if input("¿Ejecutarlo? Escribe EJECUTAR: ").strip() != "EJECUTAR":
        return "Ejecución cancelada por el usuario."
    result = subprocess.run(argv, cwd=root, text=True, capture_output=True, timeout=180)
    output = (result.stdout + result.stderr).strip()
    return f"Exit code: {result.returncode}\n{output[:12000] or '(sin salida)'}"

def call_model(server: str, model: str, messages: list[dict[str, str]], timeout: int) -> str:
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 1200,
        "stream": False,
    }).encode()
    request = urllib.request.Request(
        server.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return payload["choices"][0]["message"]["content"].strip()
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"No se pudo conectar con llama-server en {server}. "
            "Inicia llama-server con tu archivo GGUF y vuelve a intentarlo."
        ) from exc

def parse_tool(text: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) and isinstance(value.get("args", {}), dict) else None

def execute_tool(root: Path, call: dict[str, Any]) -> str:
    name, args = call.get("tool"), call.get("args", {})
    if name == "list_files":
        return list_files(root, str(args.get("path", ".")))
    if name == "read_file":
        return read_file(root, str(args.get("path", "")))
    if name == "search_text":
        return search_text(root, str(args.get("query", "")), str(args.get("path", ".")))
    if name == "write_file":
        return write_file(root, str(args.get("path", "")), str(args.get("content", "")))
    if name == "run_check":
        return run_check(root, str(args.get("check", "")))
    raise ValueError("Herramienta desconocida o no permitida.")

def main() -> int:
    parser = argparse.ArgumentParser(description="UniCodeAI Agent local para Termux")
    parser.add_argument("--workspace", default=".", help="Carpeta del proyecto")
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen3-0.6b")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if not args.server.startswith(("http://127.0.0.1:", "http://localhost:")):
        parser.error("Por seguridad, el servidor debe estar en localhost.")
    root = Path(args.workspace).expanduser().resolve()
    if not root.is_dir():
        parser.error("La carpeta de proyecto no existe.")
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    print(f"UniCodeAI Agent · Nova · Workspace: {root}")
    print("Escribe /salir para terminar, /help para ver comandos. El agente es local.")
    while True:
        try:
            prompt = input("\nTú> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nHasta luego.")
            return 0
        if not prompt:
            continue
        if prompt.lower() in {"/salir", "/exit", "/quit"}:
            return 0
        if prompt.lower() == "/help":
            print("Puedo listar, leer y buscar archivos; proponer cambios con aprobación; y ejecutar comprobaciones permitidas con aprobación.")
            continue
        messages.append({"role": "user", "content": prompt})
        try:
            for _ in range(5):
                answer = call_model(args.server, args.model, messages, args.timeout)
                tool = parse_tool(answer)
                if not tool:
                    print("\nNova> " + answer)
                    messages.append({"role": "assistant", "content": answer})
                    break
                messages.append({"role": "assistant", "content": json.dumps(tool, ensure_ascii=False)})
                try:
                    result = execute_tool(root, tool)
                except Exception as exc:
                    result = f"Error de herramienta: {type(exc).__name__}: {exc}"
                print("\n[Herramienta] " + str(tool.get("tool")))
                messages.append({"role": "user", "content": "Resultado de herramienta:\n" + result})
            else:
                print("Nova> Alcancé el límite de 5 acciones para esta solicitud. Divide la tarea.")
        except Exception as exc:
            print(f"\nError: {exc}")
            messages.pop()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

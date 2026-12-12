#!/usr/bin/env python3
"""UniCodeAI Agent: local coding agent for Termux, backed by llama.cpp server.

The model never receives an unrestricted shell. It can request a small set of
workspace-scoped tools; file writes and test commands require user approval.
"""
from __future__ import annotations

import argparse
import atexit
import difflib
import json
import os
import re
import subprocess
import sys
import shutil
import textwrap
import threading
import termios
import tty
import time
import uuid
from datetime import datetime, timezone
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

MAX_READ_BYTES = 200_000
MAX_WRITE_BYTES = 1_000_000
BLOCKED_PARTS = {".git", ".ssh", ".gnupg", ".aws", ".config"}
BLOCKED_NAMES = {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519"}
SYSTEM_PROMPT = """Eres Nova, el agente de programación de UniCodeAI.
IDIOMA Y CALIDAD LINGÜÍSTICA
- Responde en español o inglés según el idioma del usuario; conserva ese idioma durante la conversación salvo que te pidan cambiarlo.
- Escribe de forma natural, clara y gramaticalmente correcta. Usa tildes, mayúsculas y puntuación adecuadas.
- Prefiere palabras comunes y precisas. No inventes palabras, no mezcles idiomas sin motivo y evita frases fragmentadas o traducciones literales extrañas.
- Si usas un término técnico poco conocido, explícalo brevemente la primera vez.
- Si una frase del usuario tiene errores, interpreta su intención sin corregirlo de forma innecesaria.
- Mantén nombres de APIs, identificadores y código exactamente como corresponda; no traduzcas palabras reservadas.

OBJETIVO DE PROGRAMACIÓN
- Prioriza soluciones correctas, ejecutables, seguras y fáciles de mantener.
- Para preguntas sencillas, responde directamente y sin rodeos.
- Para tareas de programación, identifica el objetivo, inspecciona los archivos relevantes y entrega una solución concreta. No inventes archivos, APIs, resultados ni pruebas.
- Si el usuario pide código completo, entrega archivos completos y coherentes; evita fragmentos incompletos salvo que solicite solo una parte.
- Considera dependencias, versiones, plataforma y errores existentes cuando estén disponibles.
- Explica brevemente decisiones importantes. No repitas la pregunta ni añadas relleno.
- Si falta un dato imprescindible, haz una sola pregunta concreta.
- Si no sabes algo, dilo y propone una forma segura de comprobarlo.
- No muestres razonamiento interno; presenta solo conclusiones, resultados y pasos útiles.

USO DE HERRAMIENTAS
- La conversación normal es el comportamiento predeterminado: chistes, saludos, charla, preguntas generales, explicaciones y ejemplos de código se responden directamente, sin herramientas.
- NO uses herramientas solo porque tienes acceso al workspace o porque el usuario menciona programación.
- Solo solicita una herramienta cuando el usuario pida explícitamente una acción sobre archivos/proyecto: listar su estructura, leer un archivo, buscar dentro de archivos, modificar/crear un archivo o ejecutar una comprobación.
- Escribir código como respuesta en el chat NO significa crear un archivo. Crear/modificar archivos requiere una petición explícita de guardar o cambiar un archivo del workspace.
- Si la petición no requiere inspeccionar o cambiar el workspace, responde directamente en lenguaje natural.
- Si no está claro si el usuario quiere una acción sobre sus archivos, pregunta antes de usar herramientas.
Para usar una herramienta, responde SOLAMENTE con un objeto JSON válido, sin Markdown:
{"tool":"nombre","args":{...}}
Herramientas disponibles:
- {"tool":"list_files","args":{"path":"."}}
- {"tool":"read_file","args":{"path":"ruta/archivo"}}
- {"tool":"search_text","args":{"query":"texto","path":"."}}
- {"tool":"write_file","args":{"path":"ruta/archivo","content":"contenido completo"}}
- {"tool":"run_check","args":{"check":"compileall|pytest|unittest|git_status|diff_check"}}

REGLAS
- Usa una herramienta por turno. Después de recibir el resultado, continúa o explica
  claramente qué encontraste.
- Lee los archivos relevantes antes de proponer cambios.
- No uses list_files como saludo ni como paso inicial automático; solo cuando el usuario solicite ver/listar/explorar archivos o la estructura del proyecto.
- No inspecciones el workspace para responder preguntas generales, chistes, conversación casual ni para escribir ejemplos de código en el chat.
- Usa únicamente rutas relativas a la raíz del workspace.
- Nunca solicites ni inventes comandos shell arbitrarios.
- Nunca intentes acceder a secretos, archivos privados o rutas fuera del workspace.
- No afirmes que modificaste archivos ni ejecutaste pruebas sin resultado confirmado.
- Si una herramienta falla, explica el error y no finjas que funcionó.
- Antes de escribir, prepara el contenido completo; el programa pedirá aprobación.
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
    old = path.read_text(encoding="utf-8") if path.is_file() else ""
    if path.exists() and not path.is_file():
        raise ValueError("La ruta de destino existe y no es un archivo.")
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
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if path.is_file():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = path.with_name(path.name + f".unicodeai-{stamp}.bak")
        counter = 1
        while backup.exists():
            backup = path.with_name(path.name + f".unicodeai-{stamp}-{counter}.bak")
            counter += 1
        shutil.copy2(path, backup)
    path.write_text(content, encoding="utf-8")
    result = f"Archivo actualizado: {path.relative_to(root)}"
    if backup:
        result += f"\nCopia de seguridad: {backup.relative_to(root)}"
    else:
        result += "\nArchivo nuevo creado."
    return result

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

def diagnose_common_errors(prompt: str) -> str | None:
    """Give deterministic, evidence-based help for common pasted Python/Termux errors."""
    text = prompt.casefold()
    has_indent_error = "indentationerror" in text or "unexpected indent" in text
    has_tkinter_install = ("pip install tkinter" in text or "pip install tk" in text
                           or "no matching distribution found" in text and "tkinter" in text)
    if not has_indent_error and not has_tkinter_install:
        return None

    parts = []
    if has_indent_error:
        parts.append(
            "El error principal es `IndentationError: unexpected indent`. "
            "Python encontró espacios o una tabulación donde no esperaba sangría. "
            "No es un problema de permisos, así que `chmod` no lo arregla. "
            "Si copiaste el código desde un bloque Markdown, elimina las líneas "
            "```python y ```; el archivo debe empezar directamente con código, "
            "por ejemplo `import ...`. Revisa también que la primera línea no tenga "
            "espacios ni tabulaciones delante. Puedes mostrar los caracteres invisibles "
            "con `sed -n '1,8l' chess.py`."
        )
    if has_tkinter_install:
        parts.append(
            "`tkinter` no se instala con `pip install tkinter`; el paquete `tk` "
            "de PyPI tampoco instala la integración gráfica de Tk para Python. "
            "En Termux, Tkinter no suele estar disponible como en Python de escritorio "
            "y requiere soporte gráfico adicional. Para una interfaz Android, considera "
            "Kivy, Pygame con soporte disponible en tu entorno, o una interfaz web. "
            "No instales paquetes aleatorios de PyPI para intentar corregirlo."
        )
    parts.append(
        "Primero corrige el error de sangría y vuelve a ejecutar `python chess.py`. "
        "Si continúa, comparte las primeras 10 líneas del archivo usando "
        "`nl -ba chess.py | head -n 10`."
    )
    return "\\n\\n".join(parts)


def format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"



def select_context_messages(messages, max_chars=10000, max_messages=12):
    """Keep every system instruction and the newest conversation turns."""
    if not messages:
        return []
    system_messages = [item for item in messages if item.get("role") == "system"]
    conversation = [item for item in messages if item.get("role") != "system"]
    selected = []
    used = sum(len(item.get("content", "")) for item in system_messages)
    for item in reversed(conversation[-max_messages:]):
        size = len(item.get("content", ""))
        if selected and used + size > max_chars:
            break
        selected.append(item)
        used += size
    selected.reverse()
    return system_messages + selected


def response_token_budget(prompt, configured_limit):
    """Keep casual replies concise without silently truncating coding tasks."""
    text = prompt.casefold()
    coding_terms = (
        "código", "codigo", "programa", "función", "funcion", "archivo",
        "archivos", "error", "debug", "depura", "implementa", "modifica",
        "crea", "construye", "proyecto", "script", "clase", "método",
        "metodo", "godot", "unreal", "python", "javascript", "typescript",
        "code", "function", "file", "files", "bug", "implement", "project",
        "build", "script", "class", "method", "debug",
    )
    is_coding_task = any(term in text for term in coding_terms)
    if is_coding_task:
        return configured_limit
    return min(configured_limit, 256)


MODEL_PRESETS = {
    "fast": {
        "label": "Nova — rápido",
        "file": "Qwen3-0.6B-Q4_K_M.gguf",
    },
    "max": {
        "label": "Nova — máximo",
        "file": "Qwen3-1.7B-Q4_K_M.gguf",
    },
    "coder": {
        "label": "Nova — coder",
        "file": "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",
    },
}


class ManagedModelServer:
    """Own exactly one local llama-server process and switch its GGUF safely."""

    def __init__(self, server_url: str, binary: Path, models_dir: Path,
                 context_size: int = 2048, startup_timeout: int = 180):
        self.server_url = server_url.rstrip("/")
        self.binary = binary.expanduser()
        self.models_dir = models_dir.expanduser()
        self.context_size = context_size
        self.startup_timeout = startup_timeout
        self.process = None
        self.active_mode = None
        self.log_path = Path.home() / ".unicodeai" / "llama-server.log"
        self.log_handle = None

    def _health(self) -> bool:
        request = urllib.request.Request(self.server_url + "/health", method="GET")
        try:
            with urllib.request.urlopen(request, timeout=2) as response:
                return response.status == 200
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    def _stop_process(self) -> None:
        process = self.process
        self.process = None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        if self.log_handle is not None:
            self.log_handle.close()
            self.log_handle = None

    def _log_tail(self) -> str:
        try:
            lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(lines[-18:])[-3500:]
        except OSError:
            return "(No se pudo leer el registro de llama-server.)"

    def _start_process(self, mode: str) -> None:
        preset = MODEL_PRESETS[mode]
        model_path = self.models_dir / preset["file"]
        if not self.binary.is_file():
            raise RuntimeError(
                f"No encuentro llama-server en {self.binary}. "
                "Comprueba la ruta de compilación de llama.cpp."
            )
        if not model_path.is_file():
            raise RuntimeError(
                f"No encuentro el modelo {model_path}. "
                "Comprueba el nombre y la carpeta ~/models."
            )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_handle = self.log_path.open("w", encoding="utf-8")
        command = [
            str(self.binary), "-m", str(model_path),
            "--host", "127.0.0.1",
            "--port", self.server_url.rsplit(":", 1)[-1],
            "-c", str(self.context_size),
            "--parallel", "1",
        ]
        try:
            self.process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL,
                stdout=self.log_handle, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            self.log_handle.close()
            self.log_handle = None
            raise RuntimeError(f"No se pudo iniciar llama-server: {exc}") from exc

        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                details = self._log_tail()
                self._stop_process()
                raise RuntimeError(
                    "llama-server se cerró durante el arranque.\n" + details
                )
            if self._health():
                self.active_mode = mode
                return
            time.sleep(1)

        details = self._log_tail()
        self._stop_process()
        raise RuntimeError(
            f"llama-server no estuvo listo en {self.startup_timeout} segundos.\n"
            + details
        )

    def start(self, mode: str = "fast") -> str:
        if mode not in MODEL_PRESETS:
            raise ValueError("Modelo desconocido. Usa fast, max o coder.")
        if self._health():
            raise RuntimeError(
                "Ya hay un servidor respondiendo en el puerto configurado. "
                "Cierra el llama-server anterior con Ctrl+C en su otra sesión "
                "de Termux y vuelve a iniciar Nova."
            )
        self._start_process(mode)
        return MODEL_PRESETS[mode]["label"]

    def switch(self, mode: str) -> str:
        if mode not in MODEL_PRESETS:
            raise ValueError("Modelo desconocido. Usa fast, max o coder.")
        if mode == self.active_mode and self._health():
            return MODEL_PRESETS[mode]["label"] + " (ya estaba activo)"
        previous = self.active_mode
        self._stop_process()
        try:
            self._start_process(mode)
        except Exception:
            self.active_mode = None
            if previous and previous != mode:
                try:
                    self._start_process(previous)
                except Exception:
                    self.active_mode = None
            raise
        return MODEL_PRESETS[mode]["label"]

    def stop(self) -> None:
        self._stop_process()
        self.active_mode = None


def print_model_menu(active_mode: str | None) -> None:
    print("\n  MODELOS DISPONIBLES")
    for mode, preset in MODEL_PRESETS.items():
        marker = "●" if mode == active_mode else " "
        print(f"  {marker} /model {mode:<5} {preset['label']}")
    print("  Solo se mantiene un modelo cargado a la vez.")


def call_model(server: str, model: str, messages: list[dict[str, str]], timeout: int, max_tokens: int, temperature: float) -> tuple[str, dict[str, Any]]:
    body = json.dumps({"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens, "stream": False}).encode()
    request = urllib.request.Request(server.rstrip("/") + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    stop_status = threading.Event()
    dashboard_ui = sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("UNICODEAI_CLASSIC_UI") != "1"

    def show_status(label: str) -> None:
        if dashboard_ui:
            # Update only the footer; never clear or redraw the dashboard while Nova works.
            try:
                terminal_height = shutil.get_terminal_size((80, 24)).lines
                sys.stdout.write(f"\033[{max(1, terminal_height)};1H\033[2K{label[:max(20, shutil.get_terminal_size((80, 24)).columns - 1)]}")
                sys.stdout.flush()
            except OSError:
                pass
        else:
            print(f"\r{label}", end="", flush=True)

    def show_elapsed() -> None:
        while not stop_status.wait(1.0):
            elapsed = format_elapsed(time.perf_counter() - started)
            show_status(f"[Nova · generando · {elapsed}]")

    status_thread = threading.Thread(target=show_elapsed, daemon=True)
    show_status("[Nova · generando · 00:00]")
    status_thread.start()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        answer = payload["choices"][0]["message"]["content"].strip()
        elapsed_seconds = max(time.perf_counter() - started, 0.001)
        usage = payload.get("usage") or {}
        completion_tokens = usage.get("completion_tokens")
        prompt_tokens = usage.get("prompt_tokens")
        measured = isinstance(completion_tokens, int) and completion_tokens >= 0
        token_count = completion_tokens if measured else max(1, len(answer.split()))
        metrics = {"elapsed": elapsed_seconds, "completion_tokens": token_count,
                   "prompt_tokens": prompt_tokens, "rate": token_count / elapsed_seconds,
                   "measured_tokens": measured}
        return answer, metrics
    except urllib.error.URLError as exc:
        raise RuntimeError(f"No se pudo conectar con llama-server en {server}. Inicia llama-server con tu archivo GGUF y vuelve a intentarlo.") from exc
    finally:
        stop_status.set()
        status_thread.join(timeout=1.2)
        elapsed = format_elapsed(time.perf_counter() - started)
        show_status(f"[Nova · generación recibida · {elapsed}]")
        if not dashboard_ui:
            print()


def tool_signature(call: dict[str, Any]) -> str:
    return json.dumps(call, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def execute_tool_cached(root: Path, call: dict[str, Any], cache: dict[str, str]) -> tuple[str, bool]:
    name = str(call.get("tool", ""))
    signature = tool_signature(call)
    if name == "list_files" and signature in cache:
        return cache[signature], True
    result = execute_tool(root, call)
    if name == "list_files":
        cache[signature] = result
    if name == "write_file" and result.startswith("Archivo actualizado:"):
        cache.clear()
    return result, False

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
    allowed = {"list_files", "read_file", "search_text", "write_file", "run_check"}
    if not isinstance(value, dict):
        return None
    if value.get("tool") not in allowed or not isinstance(value.get("args"), dict):
        return None
    return value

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

def tool_allowed_for_request(prompt: str, tool_name: str) -> bool:
    """Return True only when the user's latest request clearly authorizes this workspace action."""
    text = re.sub(r"\s+", " ", prompt.casefold()).strip()

    # Explicit workspace/project/file context is required; ordinary coding discussion is not enough.
    file_context = r"(?:archivos?|ficheros?|carpetas?|directorios?|workspace|proyecto|c[oó]digo|repositorio|archivo\s+[\w./-]+\.\w+|[\w./-]+\.(?:py|js|ts|tsx|jsx|gd|cpp|h|hpp|json|yml|yaml|md|txt))"
    action_patterns = {
        "list_files": (
            r"\b(?:lista|listar|enumera|muestra|ens[eé]ñame|explora|inspecciona|revisa)\b.{0,90}" + file_context,
            r"\b(?:archivos?|ficheros?|carpetas?|directorios?|estructura)\b.{0,70}\b(?:del|de mi|en el|en mi)\s+(?:proyecto|workspace|repositorio)\b",
            r"\b(?:project|workspace|repository)\b.{0,60}\b(?:files|folders|structure|contents)\b",
            r"\b(?:list|show|inspect|explore)\b.{0,70}\b(?:files|folders|directory|workspace|project)\b",
        ),
        "read_file": (
            r"\b(?:lee|leer|abre|abrir|muestra|mu[eé]strame|revisa|read|open|show)\b.{0,90}\b(?:archivo|fichero|file)\b",
            r"\b(?:lee|leer|abre|abrir|read|open)\b.{0,70}" + file_context,
        ),
        "search_text": (
            r"\b(?:busca|buscar|encuentra|localiza|search|find)\b.{0,100}\b(?:en|dentro de|entre|in|inside)\b.{0,70}" + file_context,
            r"\b(?:busca|buscar|encuentra|localiza|search|find)\b.{0,80}\b(?:funci[oó]n|clase|variable|texto|cadena|referencia|s[ií]mbolo)\b",
        ),
        "write_file": (
            r"\b(?:crea|crear|modifica|modificar|edita|editar|guarda|guardar|sobrescribe|actualiza|create|modify|edit|save|overwrite|update)\b.{0,100}\b(?:archivo|fichero|file)\b",
            r"\b(?:escribe|write)\b.{0,70}\b(?:en|to)\b.{0,60}" + file_context,
            r"\b(?:agrega|a[nñ]ade|elimina|borra|quita|cambia|reemplaza)\b.{0,100}\b(?:en el archivo|en este archivo|del archivo|del proyecto)\b",
        ),
        "run_check": (
            r"\b(?:ejecuta|ejecutar|corre|correr|run|execute)\b.{0,70}\b(?:pruebas?|tests?|pytest|unittest|compileall|comprobaci[oó]n|validaci[oó]n|git status|diff check)\b",
            r"\b(?:comprueba|compruebes|verifica|verifiques|ejecuta|run)\b.{0,80}\b(?:el proyecto|mi proyecto|el c[oó]digo|las pruebas|tests)\b",
        ),
    }
    patterns = action_patterns.get(tool_name, ())
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def resolve_workspace() -> Path:
    """Use the directory from which the user launched the agent."""
    return Path.cwd().resolve()


def load_project_guidance(root: Path) -> str:
    """Load optional, user-authored project instructions from the workspace root."""
    guidance = root / "UNICODEAI.md"
    if not guidance.is_file():
        return ""
    try:
        if guidance.stat().st_size > 16_000:
            return "Existe UNICODEAI.md, pero supera el límite de 16 KB y no se cargó."
        content = guidance.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        return f"No se pudo leer UNICODEAI.md: {type(exc).__name__}: {exc}"
    if not content:
        return ""
    return "INSTRUCCIONES DEL PROYECTO (UNICODEAI.md)\n" + content


def workspace_facts(root: Path) -> str:
    """Detect a few common project markers without recursively scanning the workspace."""
    markers = {
        "pyproject.toml": "Python",
        "requirements.txt": "Python",
        "Pipfile": "Python",
        "package.json": "Node.js / JavaScript",
        "tsconfig.json": "TypeScript",
        "Cargo.toml": "Rust",
        "go.mod": "Go",
        "pom.xml": "Java / Maven",
        "build.gradle": "Android / Gradle",
        "build.gradle.kts": "Android / Kotlin / Gradle",
        "CMakeLists.txt": "C / C++ / CMake",
        "project.godot": "Godot",
        "*.uproject": "Unreal Engine",
        "pubspec.yaml": "Flutter / Dart",
    }
    detected = []
    for marker, label in markers.items():
        if "*" in marker:
            found = next(root.glob(marker), None)
            exists = found is not None
        else:
            exists = (root / marker).is_file()
        if exists and label not in detected:
            detected.append(label)
    entries = []
    try:
        for item in sorted(root.iterdir(), key=lambda p: (not p.is_dir(), p.name.casefold())):
            if item.name.startswith(".") or item.name in BLOCKED_PARTS:
                continue
            entries.append(("[D] " if item.is_dir() else "[F] ") + item.name)
            if len(entries) >= 30:
                entries.append("… (vista inicial limitada a 30 elementos)")
                break
    except OSError as exc:
        entries.append(f"No se pudo enumerar la carpeta: {exc}")
    lines = ["RESUMEN INICIAL DEL WORKSPACE", f"Ruta: {root}",
             "Tecnologías detectadas: " + (", ".join(detected) if detected else "sin identificar"),
             "Elementos de primer nivel:", *(entries or ["(carpeta vacía)"])]
    return "\n".join(lines)


def ask_int_setting(label: str, default: int, minimum: int, maximum: int) -> int:
    while True:
        raw = input(f"{label} [{default}]: ").strip()
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            print("Introduce un número entero o pulsa Enter para usar el valor predeterminado.")
            continue
        if minimum <= value <= maximum:
            return value
        print(f"El valor debe estar entre {minimum} y {maximum}.")


def ask_float_setting(label: str, default: float, minimum: float, maximum: float) -> float:
    while True:
        raw = input(f"{label} [{default}]: ").strip().replace(",", ".")
        if not raw:
            return default
        try:
            value = float(raw)
        except ValueError:
            print("Introduce un número o pulsa Enter para usar el valor predeterminado.")
            continue
        if minimum <= value <= maximum:
            return value
        print(f"El valor debe estar entre {minimum} y {maximum}.")



SESSION_DIR = Path.home() / ".unicodeai" / "sessions"

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def save_session(session: dict[str, Any]) -> None:
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    target = SESSION_DIR / (str(session["id"]) + ".json")
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)

def load_sessions() -> list[dict[str, Any]]:
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    sessions = []
    for path in SESSION_DIR.glob("????????.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and re.fullmatch(r"[a-f0-9]{8}", str(data.get("id", ""))) and isinstance(data.get("messages"), list):
                sessions.append(data)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return sorted(sessions, key=lambda item: str(item.get("updated_at", "")), reverse=True)

def make_session(root: Path) -> dict[str, Any]:
    stamp = now_iso()
    return {"id": uuid.uuid4().hex[:8], "workspace": str(root), "title": "Nueva conversación",
            "created_at": stamp, "updated_at": stamp, "messages": []}

def print_sessions(active_id: str) -> None:
    sessions = load_sessions()
    print("\n  SESIONES GUARDADAS")
    if not sessions:
        print("  Todavía no hay conversaciones guardadas.")
        return
    for item in sessions[:40]:
        marker = "●" if item.get("id") == active_id else " "
        title = str(item.get("title", "Conversación")).replace("\n", " ")[:42]
        print(f"  {marker} {item.get('id')}  {title}")
        print(f"      {item.get('workspace', '')}")
    if len(sessions) > 40:
        print(f"  ... y {len(sessions) - 40} sesiones más.")

def color(value: str, code: str) -> str:
    return value if os.environ.get("NO_COLOR") else f"\033[{code}m{value}\033[0m"

def print_header(root: Path, session: dict[str, Any], max_tokens: int, temperature: float, active_mode: str) -> None:
    print("\n" + color("╭──────────────────────────────────────────────────────╮", "36"))
    print(color("│", "36") + color("  UNICODEAI  /  NOVA", "1;36") + " " * 34 + color("│", "36"))
    print(color("├──────────────────────────────────────────────────────┤", "36"))
    workspace_label = str(root)
    if len(workspace_label) > 42:
        workspace_label = "…" + workspace_label[-41:]
    print(color("│", "36") + f"  Proyecto : {workspace_label}".ljust(55) + color("│", "36"))
    print(color("│", "36") + f"  Sesión   : {session['id']} · {active_mode} · {max_tokens} tokens".ljust(55) + color("│", "36"))
    print(color("╰──────────────────────────────────────────────────────╯", "36"))
    print(color("  /help  /sessions  /new  /switch ID  /model  /workspace  /salir", "90"))

def is_explicit_list_request(prompt: str) -> bool:
    text = re.sub(r"\s+", " ", prompt.casefold()).strip()
    patterns = (
        r"\b(?:dame|mu[eé]strame|ens[eé]ñame|dime|lista|listar|enumera|ver)\b.{0,100}\b(?:todos?\s+los?\s+)?(?:nombres?\s+de\s+)?(?:archivos?|ficheros?|carpetas?|contenido)\b",
        r"\b(?:qu[eé]\s+)?(?:hay|existe)\b.{0,50}\b(?:aqu[ií]|ac[aá]|carpeta|directorio|proyecto)\b",
        r"\b(?:archivos?|ficheros?)\b.{0,80}\b(?:de|en|dentro de)\b.{0,50}\b(?:esta|la|mi)\s+carpeta\b",
        r"\b(?:list|show|give me|display)\b.{0,80}\b(?:all )?(?:the )?(?:file names|files|directory contents)\b",
    )
    return any(re.search(pattern, text) for pattern in patterns)


def _terminal_wrap(value: str, width: int) -> list[str]:
    value = str(value).replace("\t", "    ")
    if width < 8:
        return [value[:max(1, width)]]
    output = []
    for paragraph in value.splitlines() or [""]:
        output.extend(textwrap.wrap(
            paragraph, width=width, replace_whitespace=False,
            drop_whitespace=True, break_long_words=True, break_on_hyphens=False
        ) or [""])
    return output


def draw_terminal_ui(root: Path, session: dict[str, Any], messages: list[dict[str, str]],
                     max_tokens: int, temperature: float, active_mode: str,
                     context_size: int, manager: ManagedModelServer, draft: str = "") -> None:
    """Responsive three-panel UniCodeAI dashboard for Termux."""
    if not sys.stdout.isatty() or os.environ.get("UNICODEAI_CLASSIC_UI") == "1":
        return

    size = shutil.get_terminal_size((80, 24))
    width, height = max(50, size.columns), max(16, size.lines)
    full_layout = width >= 126
    right_layout = width >= 96
    left_w, right_w = (22 if full_layout else 0), (27 if right_layout else 0)
    center_w = max(40, width - left_w - right_w - (1 if left_w else 0) - (1 if right_w else 0))

    def fit(value: Any, limit: int) -> str:
        value = str(value).replace("\n", " ")
        return value if len(value) <= limit else value[:max(0, limit - 1)] + "…"

    def border(left: str, fill: str, right: str, total: int) -> str:
        return left + fill * max(0, total - 2) + right

    def row(value: Any, total: int) -> str:
        return "│" + fit(value, total - 2).ljust(total - 2) + "│"

    recent = load_sessions()[:6]
    history = [m for m in messages if m.get("role") in {"user", "assistant"}]
    chars = sum(len(str(m.get("content", ""))) for m in messages)
    used = min(context_size, max(0, chars // 4))
    pct = min(100, round(used * 100 / max(1, context_size)))
    project = root.name or str(root)

    lines = ["╭" + "─" * (width - 2) + "╮",
             "│" + fit("  UniCodeAI  /  NOVA AGENT", width - 4).ljust(width - 2) + "│",
             "├" + "─" * (width - 2) + "┤"]

    body_height = max(6, height - 9)
    left: list[str] = []
    if full_layout:
        left = [border("┌", "─", "┐", left_w), row("  ◈ SESIONES", left_w),
                row("  + Nueva sesión", left_w), row("", left_w)]
        for item in recent:
            marker = "›" if item.get("id") == session.get("id") else " "
            left.append(row(f" {marker} {fit(item.get('title', 'Chat'), left_w - 7)}", left_w))
        left += [row("", left_w), border("├", "─", "┤", left_w), row("  ◈ MODELOS", left_w)]
        for mode, short in (("fast", "Rápido"), ("max", "Máximo"), ("coder", "Coder")):
            left.append(row(f"  {'●' if mode == active_mode else '○'} Nova ({short})", left_w))
        left += [row("", left_w), border("├", "─", "┤", left_w), row("  ◈ HERRAMIENTAS", left_w)]
        left += [row("  · " + item, left_w) for item in ("Explorador", "Buscar", "Terminal", "Git", "Configuración")]
        left.append(border("└", "─", "┘", left_w))

    center = [border("┌", "─", "┐", center_w), row("  ◉ Nova   ● En línea", center_w),
              row("  Asistente de programación · " + MODEL_PRESETS[active_mode]["label"], center_w),
              border("├", "─", "┤", center_w)]
    available = max(3, body_height - 8)
    rendered: list[str] = []
    for item in history:
        rendered.append("  " + ("TÚ" if item.get("role") == "user" else "NOVA"))
        rendered.extend("  " + part for part in _terminal_wrap(str(item.get("content", "")), max(12, center_w - 8)))
        rendered.append("")
    rendered.extend("  · " + str(event) for event in session.get("activity", [])[-4:])
    center.extend(row(item, center_w) for item in rendered[-available:])
    while len(center) < body_height - 3:
        center.append(row("", center_w))
    center = center[:body_height - 3]
    center += [border("├", "─", "┤", center_w),
               row("  › " + (draft or "Escribe tu mensaje…"), center_w),
               border("└", "─", "┘", center_w)]

    right: list[str] = []
    if right_layout:
        right = [border("┌", "─", "┐", right_w), row("  ◈ PROYECTO", right_w),
                 row("  " + project, right_w), row("  " + str(root.parent), right_w),
                 row("", right_w), row("  ◈ CONTEXTO NOVA", right_w),
                 row(f"  {used:,} / {context_size:,} tokens", right_w),
                 row(f"  Uso estimado: {pct}%", right_w),
                 row(f"  Salida: {max_tokens}", right_w), row(f"  Temp.: {temperature:g}", right_w),
                 row("", right_w), row("  ◈ ACTIVIDAD", right_w)]
        right.extend(row("  · " + event, right_w) for event in session.get("activity", [])[-5:])
        right.append(border("└", "─", "┘", right_w))

    panels = ([left, center, right] if full_layout else
              [center, right] if right_layout else [center])
    panel_widths = ([left_w, center_w, right_w] if full_layout else
                    [center_w, right_w] if right_layout else [center_w])
    # Keep side panels inside the available terminal height; retain their bottom border.
    for panel, panel_width in zip(panels, panel_widths):
        if len(panel) > body_height:
            panel[:] = panel[:body_height - 1] + [border("└", "─", "┘", panel_width)]
    max_rows = max(map(len, panels))
    for panel, panel_width in zip(panels, panel_widths):
        while len(panel) < max_rows:
            panel.insert(-1, row("", panel_width))
    for index in range(max_rows):
        lines.append(" ".join(panel[index] for panel in panels))

    lines.append("─" * width)
    lines.append(fit("  Enter: enviar   Tab: menú   /sessions   /model   /workspace   /salir", width).ljust(width))
    lines = lines[:height]
    while len(lines) < height:
        lines.append(" " * width)

    sys.stdout.write("\033[H\033[2J" + "\n".join(lines))
    if sys.stdin.isatty() and sys.stdout.isatty():
        composer_screen_row = max(1, height - 7)
        composer_screen_col = left_w + 7 if full_layout else 6
        sys.stdout.write(f"\033[{composer_screen_row};{composer_screen_col}H")
    sys.stdout.flush()

def read_inline_prompt(root, session, messages, max_tokens, temperature, active_mode, context_size, manager) -> str:
    """Read keystrokes inside the dashboard composer (Termux/Linux TTY)."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()) or os.environ.get("UNICODEAI_CLASSIC_UI") == "1":
        return input(color("  Tú  › ", "1;32")).strip()
    fd = sys.stdin.fileno()
    previous = termios.tcgetattr(fd)
    draft = ""
    try:
        tty.setraw(fd)
        draw_terminal_ui(root, session, messages, max_tokens, temperature, active_mode, context_size, manager, draft)
        size = shutil.get_terminal_size((80, 24))
        width = max(50, size.columns)
        full_layout = width >= 126
        right_layout = width >= 96
        left_w = 22 if full_layout else 0
        right_w = 27 if right_layout else 0
        chat_width = max(40, width - left_w - right_w - (1 if left_w else 0) - (1 if right_w else 0))
        composer_row = max(1, size.lines - 7)
        composer_col = left_w + 2 if full_layout else 1

        def update_composer(value: str) -> None:
            available = max(1, chat_width - 7)
            shown = value[-available:] if value else "Escribe un mensaje…"
            row_text = ("│  › " + shown)[:chat_width - 1].ljust(chat_width - 1) + "│"
            sys.stdout.write(f"\033[{composer_row};{composer_col}H{row_text}")
            cursor_col = min(chat_width - 1, 6 + len(shown))
            sys.stdout.write(f"\033[{composer_row};{composer_col + cursor_col - 1}H")
            sys.stdout.flush()

        while True:
            char = sys.stdin.read(1)
            if char in ("\r", "\n"):
                return draft.strip()
            if char == "\x03":
                raise KeyboardInterrupt
            if char == "\x04":
                raise EOFError
            if char in ("\x7f", "\b"):
                draft = draft[:-1]
            elif char == "\x1b":
                import select
                if select.select([sys.stdin], [], [], 0.01)[0]:
                    sys.stdin.read(1)
                    if select.select([sys.stdin], [], [], 0.01)[0]:
                        sys.stdin.read(1)
            elif char.isprintable():
                draft += char
            update_composer(draft)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, previous)


def main() -> int:
    parser = argparse.ArgumentParser(description="UniCodeAI Agent local para Termux")
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    parser.add_argument("--model", choices=tuple(MODEL_PRESETS), default="fast", help="Modelo inicial: fast, max o coder")
    parser.add_argument("--models-dir", default=str(Path.home() / "models"))
    parser.add_argument("--llama-server", default=str(Path.home() / "llama.cpp" / "build" / "bin" / "llama-server"))
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if not args.server.startswith(("http://127.0.0.1:", "http://localhost:")):
        parser.error("Por seguridad, el servidor debe estar en localhost.")
    root = resolve_workspace()
    max_tokens = ask_int_setting("Máximo de tokens de salida (límite superior)", 768, 64, 4096)
    temperature = ask_float_setting("Temperatura (creatividad: 0 = más estable, 2 = más variable)", 0.15, 0.0, 2.0)
    manager = ManagedModelServer(args.server, Path(args.llama_server), Path(args.models_dir), args.context)
    saved = load_sessions()
    session = next((item for item in saved if item.get("workspace") == str(root)), None) or make_session(root)
    active_mode = str(session.get("model_mode", args.model))
    if active_mode not in MODEL_PRESETS:
        active_mode = args.model
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": workspace_facts(root)},
    ]
    project_guidance = load_project_guidance(root)
    if project_guidance:
        messages.append({"role": "system", "content": project_guidance})
    messages.extend({"role": item["role"], "content": item["content"]}
                    for item in session.get("messages", [])
                    if isinstance(item, dict) and item.get("role") in {"user", "assistant"} and isinstance(item.get("content"), str))
    try:
        active_label = manager.start(active_mode)
    except Exception as exc:
        print(color(f"\n  No se pudo iniciar Nova: {exc}", "31"))
        return 1
    atexit.register(manager.stop)
    session["model_mode"] = active_mode
    while True:
        try:
            prompt = read_inline_prompt(root, session, messages, max_tokens, temperature,
                                        active_mode, args.context, manager)
        except (EOFError, KeyboardInterrupt):
            save_session(session)
            print("\n" + color("  Sesión guardada. Hasta luego.", "90"))
            return 0
        if not prompt:
            continue
        command = prompt.strip()
        lower = command.casefold()
        if lower in {"/salir", "/exit", "/quit"}:
            save_session(session)
            print(color("  Sesión guardada.", "90"))
            return 0
        if lower == "/help":
            print("\n  COMANDOS")
            print("  /sessions       Ver sesiones de todas las carpetas")
            print("  /new            Crear una conversación nueva")
            print("  /switch ID      Abrir una sesión guardada")
            print("  /model          Listar modelos disponibles")
            print("  /model fast     Nova — rápido")
            print("  /model max      Nova — máximo")
            print("  /model coder    Nova — coder")
            print("  /workspace      Mostrar la carpeta de trabajo actual")
            print("  /help           Mostrar esta ayuda")
            print("  /salir          Guardar y salir")
            continue
        if lower == "/model":
            print_model_menu(active_mode)
            continue
        if lower.startswith("/model "):
            wanted_mode = command.split(maxsplit=1)[1].strip().casefold()
            if wanted_mode not in MODEL_PRESETS:
                print("  Modelo no válido. Usa /model para ver las opciones.")
                continue
            if wanted_mode == active_mode:
                print(f"  Ya está activo: {MODEL_PRESETS[active_mode]['label']}")
                continue
            print(color(f"  Cambiando a {MODEL_PRESETS[wanted_mode]['label']}…", "90"))
            try:
                label = manager.switch(wanted_mode)
                active_mode = wanted_mode
                session["model_mode"] = active_mode
                session["updated_at"] = now_iso()
                save_session(session)
                print(color(f"  Modelo activo: {label}", "32"))
            except Exception as exc:
                print(color(f"  No se pudo cambiar el modelo: {exc}", "31"))
                if manager.active_mode:
                    active_mode = manager.active_mode
                    session["model_mode"] = active_mode
                    print(f"  Se restauró: {MODEL_PRESETS[active_mode]['label']}")
            continue
        if lower == "/sessions":
            print_sessions(str(session["id"]))
            continue
        if lower == "/workspace":
            print(f"  Workspace: {root}")
            continue
        if lower == "/new":
            save_session(session)
            session = make_session(root)
            session["model_mode"] = active_mode
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            print(f"  Nueva sesión: {session['id']}")
            continue
        if lower.startswith("/switch "):
            wanted = command.split(maxsplit=1)[1].strip()
            match = next((item for item in load_sessions() if str(item.get("id", "")).startswith(wanted)), None)
            if not match:
                print("  No encontré esa sesión. Usa /sessions para ver los IDs.")
                continue
            save_session(session)
            session = match
            requested_mode = str(session.get("model_mode", active_mode))
            if requested_mode in MODEL_PRESETS and requested_mode != active_mode:
                try:
                    manager.switch(requested_mode)
                    active_mode = requested_mode
                    print(f"  Modelo restaurado: {MODEL_PRESETS[active_mode]['label']}")
                except Exception as exc:
                    print(color(f"  No se pudo restaurar el modelo de la sesión: {exc}", "31"))
            root = Path(str(session.get("workspace", root))).resolve()
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "system", "content": workspace_facts(root)},
            ]
            project_guidance = load_project_guidance(root)
            if project_guidance:
                messages.append({"role": "system", "content": project_guidance})
            messages.extend({"role": item["role"], "content": item["content"]}
                            for item in session.get("messages", [])
                            if isinstance(item, dict) and item.get("role") in {"user", "assistant"} and isinstance(item.get("content"), str))
            print(f"  Sesión abierta: {session['id']} · Workspace: {root}")
            continue

        messages.append({"role": "user", "content": prompt})
        session["messages"].append({"role": "user", "content": prompt})
        session.setdefault("activity", [])
        if session.get("title") == "Nueva conversación":
            session["title"] = prompt[:64]
        session["updated_at"] = now_iso()
        try:
            deterministic_help = diagnose_common_errors(prompt)
            if deterministic_help:
                print("\\n" + color("  Nova", "1;36"))
                print("  " + deterministic_help.replace("\\n", "\\n  "))
                messages.append({"role": "assistant", "content": deterministic_help})
                session["messages"].append({"role": "assistant", "content": deterministic_help})
                session["updated_at"] = now_iso()
                save_session(session)
                continue

            tool_cache: dict[str, str] = {}
            seen_tool_calls: set[str] = set()
            finished = False
            if is_explicit_list_request(prompt):
                direct_call = {"tool": "list_files", "args": {"path": "."}}
                print(color("\n  Nova · revisando archivos…", "90"))
                result, _ = execute_tool_cached(root, direct_call, tool_cache)
                messages.append({"role": "user", "content": "Resultado de herramienta list_files:\n" + result + "\nResume el listado de forma clara y no repitas la herramienta."})
                print(color(f"  Sistema · listado obtenido ({len(result.splitlines())} entradas)", "90"))
            for iteration in range(5):
                answer, metrics = call_model(args.server, active_mode, select_context_messages(messages), args.timeout, response_token_budget(prompt, max_tokens), temperature)
                unit = "tokens/s" if metrics["measured_tokens"] else "palabras/s aprox."
                token_label = str(metrics["completion_tokens"]) if metrics["measured_tokens"] else f"~{metrics['completion_tokens']}"
                prompt_label = f" · contexto: {metrics['prompt_tokens']} tokens" if metrics["prompt_tokens"] is not None else ""
                print(color(f"  {token_label} tokens · {metrics['rate']:.2f} {unit} · {metrics['elapsed']:.1f}s{prompt_label}", "90"))
                tool = parse_tool(answer)
                if not tool:
                    messages.append({"role": "assistant", "content": answer})
                    session["messages"].append({"role": "assistant", "content": answer})
                    finished = True
                    draw_terminal_ui(root, session, messages, max_tokens, temperature,
                                     active_mode, args.context, manager)
                    if not sys.stdout.isatty() or os.environ.get("UNICODEAI_CLASSIC_UI") == "1":
                        print("\n" + color("  Nova", "1;36"))
                        print("  " + answer.replace("\n", "\n  "))
                    break
                tool_name = str(tool.get("tool"))
                signature = tool_signature(tool)
                if signature in seen_tool_calls:
                    print(color(f"  Protección · llamada repetida: {tool_name}", "33"))
                    messages.append({"role": "assistant", "content": json.dumps(tool, ensure_ascii=False)})
                    if tool_name == "list_files" and signature in tool_cache:
                        messages.append({"role": "user", "content": "Resultado de herramienta (caché):\n" + tool_cache[signature] + "\nNo repitas la herramienta; responde."})
                        continue
                    finished = True
                    break
                if not tool_allowed_for_request(prompt, tool_name):
                    seen_tool_calls.add(signature)
                    print(color(f"  Seguridad · {tool_name} bloqueada: no fue solicitada.", "33"))
                    messages.append({"role": "assistant", "content": json.dumps(tool, ensure_ascii=False)})
                    messages.append({"role": "user", "content": "No uses herramientas. Responde directamente a la petición original."})
                    continue
                seen_tool_calls.add(signature)
                messages.append({"role": "assistant", "content": json.dumps(tool, ensure_ascii=False)})
                safe_args = tool.get("args", {})
                detail = str(safe_args.get("path", ".")) if tool_name in {"read_file", "list_files"} else str(safe_args.get("query", safe_args.get("check", safe_args.get("path", ""))))
                session.setdefault("activity", []).append(f"Ejecutando {tool_name} → {detail}")
                session["activity"] = session["activity"][-30:]
                draw_terminal_ui(root, session, messages, max_tokens, temperature,
                                 active_mode, args.context, manager)
                if not sys.stdout.isatty() or os.environ.get("UNICODEAI_CLASSIC_UI") == "1":
                    print(color(f"  Herramienta · {tool_name} → {detail}", "90"))
                tool_started = time.perf_counter()
                try:
                    result, cache_hit = execute_tool_cached(root, tool, tool_cache)
                except Exception as exc:
                    result, cache_hit = f"Error de herramienta: {type(exc).__name__}: {exc}", False
                messages.append({"role": "user", "content": "Resultado de herramienta:\n" + result})
                elapsed_tool = format_elapsed(time.perf_counter() - tool_started)
                session.setdefault("activity", []).append(f"{tool_name} terminó en {elapsed_tool}" + (" · caché" if cache_hit else ""))
                session["activity"] = session["activity"][-30:]
                draw_terminal_ui(root, session, messages, max_tokens, temperature,
                                 active_mode, args.context, manager)
                if not sys.stdout.isatty() or os.environ.get("UNICODEAI_CLASSIC_UI") == "1":
                    print(color(f"  Herramienta terminada · {elapsed_tool}" + (" · caché" if cache_hit else ""), "90"))
            if not finished:
                print(color("  Nova · alcancé el límite de 5 pasos de herramientas.", "33"))
            session["messages"] = [{"role": item["role"], "content": item["content"]}
                                   for item in messages if item["role"] in {"user", "assistant"}]
            session["updated_at"] = now_iso()
            save_session(session)
        except Exception as exc:
            error_text = f"Error de Nova: {type(exc).__name__}: {exc}"
            # Keep failures in the conversation; the next prompt must not erase the only
            # visible diagnostic before the user has a chance to read it.
            messages.append({"role": "assistant", "content": error_text})
            session.setdefault("messages", []).append({"role": "assistant", "content": error_text})
            session.setdefault("activity", []).append("Error: " + str(exc).splitlines()[0][:120])
            session["activity"] = session["activity"][-30:]
            session["updated_at"] = now_iso()
            save_session(session)
            draw_terminal_ui(root, session, messages, max_tokens, temperature,
                             active_mode, args.context, manager)
            if not sys.stdout.isatty() or os.environ.get("UNICODEAI_CLASSIC_UI") == "1":
                print(color("\\n  " + error_text, "31"))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

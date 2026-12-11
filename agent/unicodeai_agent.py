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
import threading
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

def format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"



def select_context_messages(messages, max_chars=10000, max_messages=12):
    """Keep the system prompt and newest turns to reduce prompt evaluation."""
    if not messages:
        return []
    system = messages[0] if messages[0].get("role") == "system" else None
    conversation = messages[1:] if system else messages[:]
    selected = []
    used = len(system.get("content", "")) if system else 0
    for item in reversed(conversation[-max_messages:]):
        size = len(item.get("content", ""))
        if selected and used + size > max_chars:
            break
        selected.append(item)
        used += size
    selected.reverse()
    return ([system] if system else []) + selected


def response_token_budget(prompt, configured_limit):
    """Limit casual answers; preserve more output room for coding tasks."""
    words = ("código", "codigo", "programa", "función", "funcion", "archivo", "error", "debug", "implementa", "modifica", "crea", "proyecto", "code", "function", "file", "bug", "implement", "project")
    return min(configured_limit, 768 if any(word in prompt.casefold() for word in words) else 256)

def call_model(server: str, model: str, messages: list[dict[str, str]], timeout: int, max_tokens: int, temperature: float) -> tuple[str, dict[str, Any]]:
    body = json.dumps({"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens, "stream": False}).encode()
    request = urllib.request.Request(server.rstrip("/") + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    stop_status = threading.Event()

    def show_elapsed() -> None:
        while not stop_status.wait(1.0):
            elapsed = format_elapsed(time.perf_counter() - started)
            print(f"\r[Nova · generando · {elapsed}] ", end="", flush=True)

    status_thread = threading.Thread(target=show_elapsed, daemon=True)
    print("[Nova · generando · 00:00]", end="", flush=True)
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
        print(f"\r[Nova · generación recibida · {elapsed}]".ljust(48), flush=True)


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

def print_header(root: Path, session: dict[str, Any], max_tokens: int, temperature: float) -> None:
    print("\n" + color("╭──────────────────────────────────────────────────────╮", "36"))
    print(color("│", "36") + color("  UNICODEAI  /  NOVA", "1;36") + " " * 34 + color("│", "36"))
    print(color("├──────────────────────────────────────────────────────┤", "36"))
    print(color("│", "36") + f"  Proyecto : {str(root)[-42:]}".ljust(55) + color("│", "36"))
    print(color("│", "36") + f"  Sesión   : {session['id']} · {max_tokens} tokens · temp {temperature}".ljust(55) + color("│", "36"))
    print(color("╰──────────────────────────────────────────────────────╯", "36"))
    print(color("  /help  /sessions  /new  /switch ID  /workspace  /salir", "90"))

def is_explicit_list_request(prompt: str) -> bool:
    text = re.sub(r"\s+", " ", prompt.casefold()).strip()
    patterns = (
        r"\b(?:dame|mu[eé]strame|ens[eé]ñame|dime|lista|listar|enumera|ver)\b.{0,100}\b(?:todos?\s+los?\s+)?(?:nombres?\s+de\s+)?(?:archivos?|ficheros?|carpetas?|contenido)\b",
        r"\b(?:qu[eé]\s+)?(?:hay|existe)\b.{0,50}\b(?:aqu[ií]|ac[aá]|carpeta|directorio|proyecto)\b",
        r"\b(?:archivos?|ficheros?)\b.{0,80}\b(?:de|en|dentro de)\b.{0,50}\b(?:esta|la|mi)\s+carpeta\b",
        r"\b(?:list|show|give me|display)\b.{0,80}\b(?:all )?(?:the )?(?:file names|files|directory contents)\b",
    )
    return any(re.search(pattern, text) for pattern in patterns)

def main() -> int:
    parser = argparse.ArgumentParser(description="UniCodeAI Agent local para Termux")
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen3-0.6b")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if not args.server.startswith(("http://127.0.0.1:", "http://localhost:")):
        parser.error("Por seguridad, el servidor debe estar en localhost.")
    root = resolve_workspace()
    max_tokens = ask_int_setting("Máximo de tokens de salida (límite superior)", 768, 64, 4096)
    temperature = ask_float_setting("Temperatura (creatividad: 0 = más estable, 2 = más variable)", 0.15, 0.0, 2.0)
    saved = load_sessions()
    session = next((item for item in saved if item.get("workspace") == str(root)), None) or make_session(root)
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend({"role": item["role"], "content": item["content"]}
                    for item in session.get("messages", [])
                    if isinstance(item, dict) and item.get("role") in {"user", "assistant"} and isinstance(item.get("content"), str))
    print_header(root, session, max_tokens, temperature)
    if session.get("messages"):
        print(color(f"  Conversación recuperada · {len(session['messages'])} mensajes", "90"))
    while True:
        try:
            prompt = input(color("\n  Tú  › ", "1;32")).strip()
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
            print("  /workspace      Mostrar la carpeta de trabajo actual")
            print("  /help           Mostrar esta ayuda")
            print("  /salir          Guardar y salir")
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
            root = Path(str(session.get("workspace", root))).resolve()
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            messages.extend({"role": item["role"], "content": item["content"]}
                            for item in session.get("messages", [])
                            if isinstance(item, dict) and item.get("role") in {"user", "assistant"} and isinstance(item.get("content"), str))
            print(f"  Sesión abierta: {session['id']} · Workspace: {root}")
            continue

        messages.append({"role": "user", "content": prompt})
        session["messages"].append({"role": "user", "content": prompt})
        if session.get("title") == "Nueva conversación":
            session["title"] = prompt[:64]
        session["updated_at"] = now_iso()
        try:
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
                answer, metrics = call_model(args.server, args.model, select_context_messages(messages), args.timeout, response_token_budget(prompt, max_tokens), temperature)
                unit = "tokens/s" if metrics["measured_tokens"] else "palabras/s aprox."
                token_label = str(metrics["completion_tokens"]) if metrics["measured_tokens"] else f"~{metrics['completion_tokens']}"
                prompt_label = f" · contexto: {metrics['prompt_tokens']} tokens" if metrics["prompt_tokens"] is not None else ""
                print(color(f"  {token_label} tokens · {metrics['rate']:.2f} {unit} · {metrics['elapsed']:.1f}s{prompt_label}", "90"))
                tool = parse_tool(answer)
                if not tool:
                    print("\n" + color("  Nova", "1;36"))
                    print("  " + answer.replace("\n", "\n  "))
                    messages.append({"role": "assistant", "content": answer})
                    session["messages"].append({"role": "assistant", "content": answer})
                    finished = True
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
                print(color(f"  Herramienta · {tool_name} → {detail}", "90"))
                tool_started = time.perf_counter()
                try:
                    result, cache_hit = execute_tool_cached(root, tool, tool_cache)
                except Exception as exc:
                    result, cache_hit = f"Error de herramienta: {type(exc).__name__}: {exc}", False
                messages.append({"role": "user", "content": "Resultado de herramienta:\n" + result})
                print(color(f"  Herramienta terminada · {format_elapsed(time.perf_counter() - tool_started)}" + (" · caché" if cache_hit else ""), "90"))
            if not finished:
                print(color("  Nova · alcancé el límite de 5 pasos de herramientas.", "33"))
            session["messages"] = [{"role": item["role"], "content": item["content"]}
                                   for item in messages if item["role"] in {"user", "assistant"}]
            session["updated_at"] = now_iso()
            save_session(session)
        except Exception as exc:
            print(color(f"\n  Error: {exc}", "31"))
            if messages and messages[-1].get("role") == "user":
                messages.pop()
            if session["messages"] and session["messages"][-1].get("role") == "user":
                session["messages"].pop()
            save_session(session)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

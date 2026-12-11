import importlib.util
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

MODULE = Path(__file__).with_name("unicodeai_agent.py")
SPEC = importlib.util.spec_from_file_location("unicodeai_agent", MODULE)
agent = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(agent)

class AgentSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        (self.root / "src").mkdir()
        (self.root / "src" / "hello.py").write_text("print('hola')\n", encoding="utf-8")
        (self.root / ".env").write_text("TOKEN=private\n", encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_reads_workspace_file(self):
        self.assertIn("hola", agent.read_file(self.root, "src/hello.py"))

    def test_write_file_creates_nested_directories_after_approval(self):
        with patch("builtins.input", return_value="APLICAR"):
            result = agent.write_file(self.root, "new/nested/app.py", "print('ok')\\n")
        self.assertIn("Archivo nuevo creado", result)
        self.assertEqual((self.root / "new/nested/app.py").read_text(encoding="utf-8"), "print('ok')\\n")

    def test_write_file_creates_backup_before_overwriting(self):
        target = self.root / "src/hello.py"
        with patch("builtins.input", return_value="APLICAR"):
            result = agent.write_file(self.root, "src/hello.py", "print('nuevo')\\n")
        self.assertIn("Copia de seguridad:", result)
        backups = list(target.parent.glob("hello.py.unicodeai-*.bak"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(encoding="utf-8"), "print('hola')\\n")
        self.assertEqual(target.read_text(encoding="utf-8"), "print('nuevo')\\n")

    def test_write_file_cancel_keeps_original_unchanged(self):
        target = self.root / "src/hello.py"
        with patch("builtins.input", return_value="NO"):
            result = agent.write_file(self.root, "src/hello.py", "print('nuevo')\\n")
        self.assertIn("cancelado", result)
        self.assertEqual(target.read_text(encoding="utf-8"), "print('hola')\\n")

    def test_blocks_parent_traversal(self):
        with self.assertRaises(ValueError):
            agent.safe_path(self.root, "../outside.txt")

    def test_blocks_env_file(self):
        with self.assertRaises(ValueError):
            agent.safe_path(self.root, ".env")

    def test_blocks_git_directory(self):
        with self.assertRaises(ValueError):
            agent.safe_path(self.root, ".git/config")

    def test_workspace_defaults_to_current_directory(self):
        original = Path.cwd()
        try:
            import os
            os.chdir(self.root)
            self.assertEqual(agent.resolve_workspace(), self.root)
        finally:
            os.chdir(original)

    def test_token_setting_uses_default_on_empty_input(self):
        with patch("builtins.input", return_value=""):
            self.assertEqual(agent.ask_int_setting("Tokens", 1200, 64, 8192), 1200)

    def test_token_setting_accepts_valid_value(self):
        with patch("builtins.input", side_effect=["abc", "256"]):
            self.assertEqual(agent.ask_int_setting("Tokens", 1200, 64, 8192), 256)

    def test_temperature_setting_accepts_comma_decimal(self):
        with patch("builtins.input", return_value="0,7"):
            self.assertEqual(agent.ask_float_setting("Temperatura", 0.15, 0.0, 2.0), 0.7)

    def test_temperature_setting_uses_default_on_empty_input(self):
        with patch("builtins.input", return_value=""):
            self.assertEqual(agent.ask_float_setting("Temperatura", 0.15, 0.0, 2.0), 0.15)

    def test_context_selection_keeps_system_and_recent_messages(self):
        messages = [{"role": "system", "content": "SYSTEM"}]
        messages.extend({"role": "user", "content": f"m{i}"} for i in range(20))
        selected = agent.select_context_messages(messages, max_chars=100, max_messages=4)
        self.assertEqual(selected[0]["content"], "SYSTEM")
        self.assertEqual([m["content"] for m in selected[1:]], ["m16", "m17", "m18", "m19"])

    def test_response_budget_is_shorter_for_casual_chat(self):
        self.assertEqual(agent.response_token_budget("Cuéntame un chiste", 768), 256)

    def test_response_budget_allows_more_for_coding(self):
        self.assertEqual(agent.response_token_budget("Corrige este código", 768), 768)

    def test_diagnoses_indentation_error_as_formatting_not_permissions(self):
        answer = agent.diagnose_common_errors(
            "IndentationError: unexpected indent\nchmod +r chess.py"
        )
        self.assertIn("No es un problema de permisos", answer)
        self.assertIn("Markdown", answer)
        self.assertIsNone(agent.diagnose_common_errors("Cuéntame un chiste"))

    def test_explains_tkinter_is_not_installed_with_pip(self):
        answer = agent.diagnose_common_errors(
            "pip install tkinter\nNo matching distribution found"
        )
        self.assertIn("no se instala con", answer)
        self.assertIn("Termux", answer)

    def test_model_presets_match_downloaded_gguf_names(self):
        self.assertEqual(agent.MODEL_PRESETS["fast"]["file"], "Qwen3-0.6B-Q4_K_M.gguf")
        self.assertEqual(agent.MODEL_PRESETS["max"]["file"], "Qwen3-1.7B-Q4_K_M.gguf")
        self.assertEqual(agent.MODEL_PRESETS["coder"]["file"], "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")

    def test_model_switch_changes_only_to_known_modes(self):
        manager = agent.ManagedModelServer("http://127.0.0.1:8080", Path("/bin/true"), self.root)
        manager.active_mode = "fast"
        with (
            patch.object(manager, "_health", return_value=False),
            patch.object(manager, "_stop_process") as stop,
            patch.object(manager, "_start_process", side_effect=lambda mode: setattr(manager, "active_mode", mode)),
        ):
            label = manager.switch("coder")
        self.assertEqual(manager.active_mode, "coder")
        self.assertIn("Qwen2.5-Coder", label)
        stop.assert_called_once()
    def test_model_switch_rejects_unknown_mode(self):
        manager = agent.ManagedModelServer("http://127.0.0.1:8080", Path("/bin/true"), self.root)
        with self.assertRaises(ValueError):
            manager.switch("unknown")

    def test_formats_elapsed_time(self):
        self.assertEqual(agent.format_elapsed(0), "00:00")
        self.assertEqual(agent.format_elapsed(65), "01:05")
        self.assertEqual(agent.format_elapsed(3661), "01:01:01")

    def test_tool_signature_is_stable(self):
        first = {"tool": "list_files", "args": {"path": "."}}
        second = {"args": {"path": "."}, "tool": "list_files"}
        self.assertEqual(agent.tool_signature(first), agent.tool_signature(second))

    def test_list_files_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root / "one.txt").write_text("one", encoding="utf-8")
            call = {"tool": "list_files", "args": {"path": "."}}
            cache = {}
            first, first_hit = agent.execute_tool_cached(root, call, cache)
            second, second_hit = agent.execute_tool_cached(root, call, cache)
            self.assertEqual(first, second)
            self.assertFalse(first_hit)
            self.assertTrue(second_hit)

    def test_casual_joke_does_not_authorize_tools(self):
        self.assertFalse(agent.tool_allowed_for_request("Cuéntame un chiste", "list_files"))
        self.assertFalse(agent.tool_allowed_for_request("Tell me a joke", "list_files"))

    def test_general_programming_question_does_not_authorize_tools(self):
        self.assertFalse(agent.tool_allowed_for_request("Explícame qué es una clase en Python", "list_files"))
        self.assertFalse(agent.tool_allowed_for_request("Write a Python function in the chat", "write_file"))

    def test_explicit_workspace_requests_authorize_matching_tools(self):
        self.assertTrue(agent.tool_allowed_for_request("Lista los archivos del proyecto", "list_files"))
        self.assertTrue(agent.tool_allowed_for_request("Lee el archivo src/main.py", "read_file"))
        self.assertTrue(agent.tool_allowed_for_request("Busca la función login en el código", "search_text"))
        self.assertTrue(agent.tool_allowed_for_request("Modifica el archivo src/main.py", "write_file"))
        self.assertTrue(agent.tool_allowed_for_request("Ejecuta las pruebas pytest", "run_check"))

    def test_workspace_request_does_not_authorize_unrelated_tool(self):
        self.assertFalse(agent.tool_allowed_for_request("Lista los archivos del proyecto", "write_file"))

    def test_parses_tool_json(self):
        parsed = agent.parse_tool('{"tool":"list_files","args":{"path":"."}}')
        self.assertEqual(parsed["tool"], "list_files")

    def test_ignores_plain_text(self):
        self.assertIsNone(agent.parse_tool("Hola, soy Nova."))

    def test_ignores_unknown_tool(self):
        self.assertIsNone(agent.parse_tool('{"tool":"shell","args":{"command":"pwd"}}'))

    def test_ignores_json_without_args(self):
        self.assertIsNone(agent.parse_tool('{"tool":"list_files"}'))

    def test_parses_fenced_tool_json(self):
        parsed = agent.parse_tool('```json\n{"tool":"list_files","args":{"path":"."}}\n```')
        self.assertEqual(parsed["tool"], "list_files")


    def test_natural_spanish_file_listing_requests_are_detected(self):
        examples = [
            "dame todos los archivos que hay en la carpeta",
            "dime los nombres de todos los archivos de esta carpeta",
            "muéstrame los archivos de aquí",
            "lista el contenido de esta carpeta",
        ]
        for prompt in examples:
            with self.subTest(prompt=prompt):
                self.assertTrue(agent.is_explicit_list_request(prompt))

    def test_normal_chat_is_not_a_file_listing_request(self):
        self.assertFalse(agent.is_explicit_list_request("Cuéntame un chiste"))
        self.assertFalse(agent.is_explicit_list_request("¿Qué es una carpeta?"))

    def test_sessions_persist_and_load_across_workspaces(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(agent, "SESSION_DIR", Path(folder)):
                session = agent.make_session(self.root)
                session["messages"].append({"role": "user", "content": "Hola Nova"})
                agent.save_session(session)
                loaded = agent.load_sessions()
                self.assertEqual(len(loaded), 1)
                self.assertEqual(loaded[0]["id"], session["id"])
                self.assertEqual(loaded[0]["workspace"], str(self.root))
                self.assertEqual(loaded[0]["messages"][0]["content"], "Hola Nova")

if __name__ == "__main__":
    unittest.main()

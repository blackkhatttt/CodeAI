import importlib.util
import tempfile
import unittest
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

    def test_blocks_parent_traversal(self):
        with self.assertRaises(ValueError):
            agent.safe_path(self.root, "../outside.txt")

    def test_blocks_env_file(self):
        with self.assertRaises(ValueError):
            agent.safe_path(self.root, ".env")

    def test_blocks_git_directory(self):
        with self.assertRaises(ValueError):
            agent.safe_path(self.root, ".git/config")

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

if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

from app import tools
from app.tools import procurar
from app.tools.context import ToolContext
from app.tools.sandbox import ToolError

ADMIN_CTX = ToolContext(user_id="admin-de-teste", is_admin=True)
USER_CTX = ToolContext(user_id="conta-comum-de-teste", is_admin=False)


def _args(nome, tipo="tudo"):
    return procurar.Args(nome=nome, tipo=tipo)


class ProcurarTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name).resolve()
        self.a, self.b = base / "Projeto", base / "Desktop"
        for p in (
            self.a / "frontend" / "assets",
            self.a / "backend" / "node_modules" / "frontend-lib",
            self.a / ".git" / "frontend",
            self.b / "Relatórios" / "Área de Trabalho",
        ):
            p.mkdir(parents=True)
        (self.a / "backend" / "frontend.md").write_text("x", encoding="utf-8")
        (self.b / ".env.frontend").write_text("segredo", encoding="utf-8")
        self.roots = (self.a, self.b)

    def tearDown(self):
        self._tmp.cleanup()

    def names(self, nome, tipo="tudo"):
        found, _ = procurar.search(_args(nome, tipo), self.roots)
        return [(is_dir, p) for is_dir, p in found]

    def test_finds_across_all_roots(self):
        found = self.names("relat")
        self.assertEqual(found, [(True, self.b / "Relatórios")])
        self.assertIn((True, self.a / "frontend"), self.names("frontend"))

    def test_ignores_case_and_accents(self):
        self.assertEqual(self.names("AREA de trabalho", "pasta"), [(True, self.b / "Relatórios" / "Área de Trabalho")])

    def test_exact_folder_first_and_type_filter(self):
        found = self.names("frontend")
        self.assertEqual(found[0], (True, self.a / "frontend"))
        self.assertIn((False, self.a / "backend" / "frontend.md"), found)
        self.assertEqual(self.names("frontend", "arquivo"), [(False, self.a / "backend" / "frontend.md")])

    def test_skips_sensitive_and_heavy_folders(self):
        paths = [p for _, p in self.names("frontend")]
        self.assertNotIn(self.a / ".git" / "frontend", paths)
        self.assertNotIn(self.a / "backend" / "node_modules" / "frontend-lib", paths)
        self.assertNotIn(self.b / ".env.frontend", paths)

    def test_nested_roots_are_not_duplicated(self):
        found, _ = procurar.search(_args("assets"), (self.a, self.a / "frontend"))
        self.assertEqual(found, [(True, self.a / "frontend" / "assets")])

    def test_rejects_paths_as_names(self):
        for nome in ("a/b", "..\\x", "   "):
            with self.subTest(nome=nome), self.assertRaises((ToolError, ValueError)):
                procurar.search(_args(nome), self.roots)

    def test_registered_as_admin_only_read_tool(self):
        tool = tools.TOOLS["procurar"]
        self.assertEqual(tool.risk, tools.Risk.READ)
        offered = lambda ctx: [s["function"]["name"] for s in tools.ollama_schemas(ctx)]
        self.assertIn("procurar", offered(ADMIN_CTX))
        self.assertNotIn("procurar", offered(USER_CTX))


if __name__ == "__main__":
    unittest.main()

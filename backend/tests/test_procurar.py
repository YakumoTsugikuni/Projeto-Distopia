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

    def test_finds_the_allowed_folders_themselves(self):
        self.assertEqual(self.names("desktop"), [(True, self.b)])
        self.assertEqual(self.names("desktop", "arquivo"), [])

    def test_exact_folder_comes_with_its_contents(self):
        import dataclasses
        from unittest import mock

        fake = dataclasses.replace(procurar.settings, allowed_roots=self.roots)
        with mock.patch("app.tools.procurar.settings", fake), mock.patch("app.tools.sandbox.settings", fake):
            out = procurar.run(_args("Desktop", "pasta"))
            self.assertIn(f"Conteúdo de {self.b}:", out)
            self.assertIn("[PASTA] Relatórios", out)
            self.assertNotIn(".env.frontend", out)
            self.assertNotIn("Conteúdo de", procurar.run(_args("relat")))  # parcial: só caminhos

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



class PlaceholderTest(unittest.TestCase):
    def test_rejects_example_paths_and_contents(self):
        from app.tools import criar_arquivo, criar_pasta, describe
        bad_files = [
            ("caminho/para/o/arquivo.txt", "oi"),
            (r"path\to\file.txt", "oi"),
            ("<nome>.txt", "oi"),
            ("notas.txt", "Conteúdo do arquivo"),
            ("notas.txt", "  conteudo  "),
        ]
        for caminho, conteudo in bad_files:
            with self.subTest(caminho=caminho, conteudo=conteudo), self.assertRaises(ToolError):
                describe(tools.TOOLS["criar_arquivo"], criar_arquivo.Args(caminho=caminho, conteudo=conteudo))
        with self.assertRaises(ToolError):
            describe(tools.TOOLS["criar_pasta"], criar_pasta.Args(caminho="caminho/para/nome_da_pasta"))

    def test_real_names_pass(self):
        from app.tools.sandbox import reject_placeholder
        for caminho, conteudo in (("notas.txt", "comprar pão"), ("para/fazer.txt", "conteúdo: 3 itens"), ("Caminhos/x.md", "a")):
            with self.subTest(caminho=caminho):
                reject_placeholder(caminho, conteudo)


class InventedNameTest(unittest.TestCase):
    def test_names_must_come_from_the_request(self):
        from app.tools.sandbox import invented_name
        invented = [("novo_arquivo.txt", "crie um arquivo"), ("nova_pasta", "crie uma pasta"),
                    ("NovaPasta", "crie uma pasta"), ("", "crie um arquivo"), ("documento.txt", "crie um arquivo")]
        given = [("notas.txt", "crie um arquivo notas.txt com o texto comprar pão"),
                 ("C:/Users/x/Desktop/Testes", "crie a pasta Testes no desktop"),
                 ("soma.py", "crie um script python que soma dois números"),
                 ("lista_compras.txt", "salve minha lista de compras num arquivo"),
                 ("Relatório Final.md", "crie relatório final.md")]
        for path, request in invented:
            with self.subTest(path=path):
                self.assertTrue(invented_name(path, request))
        for path, request in given:
            with self.subTest(path=path):
                self.assertFalse(invented_name(path, request))


if __name__ == "__main__":
    unittest.main()

"""criar_estrutura: várias pastas e arquivos vazios com uma confirmação só."""
import asyncio
import json
import unittest

import httpx

from . import ROOT
from app import agent, confirmations, honesty, tools
from app.tools.context import ToolContext
from app.tools.sandbox import ToolError

ADMIN_CTX = ToolContext(user_id="admin-de-teste", is_admin=True)
USER_CTX = ToolContext(user_id="conta-comum-de-teste", is_admin=False)

# A árvore do caso real (pedido "certo, agora crie la onde eu pedi").
ITENS = [
    "backend/src/app.js",
    "backend/src/routes/index.js",
    "backend/src/routes/file.js",
    "backend/src/models/",
    "backend/src/utils/ollama.js",
    "backend/package.json",
    "frontend/",
]


def run_tool(args, approved=False, context=ADMIN_CTX):
    async def go():
        prepared = tools.prepare("criar_estrutura", args, context)
        if isinstance(prepared, tools.ToolResult):
            return prepared
        return await tools.run(*prepared, context, approved=approved)

    return asyncio.run(go())


class CreateStructureTest(unittest.TestCase):
    def test_needs_approval_then_creates_everything_empty(self):
        args = {"raiz": "parquinho1", "itens": ITENS}
        self.assertFalse(run_tool(args).ok)
        self.assertFalse((ROOT / "parquinho1").exists())

        tool, parsed = tools.prepare("criar_estrutura", args, ADMIN_CTX)
        summary, detail = tools.describe(tool, parsed)
        self.assertIn("6 pasta(s) e 5 arquivo(s)", summary)  # backend, src, routes, models, utils, frontend
        self.assertIn("    routes/", detail)
        self.assertIn("      index.js", detail)

        result = run_tool(args, approved=True)
        self.assertTrue(result.ok, result.output)
        base = ROOT / "parquinho1"
        self.assertEqual((base / "backend/src/routes/index.js").read_bytes(), b"")
        self.assertTrue((base / "backend/src/models").is_dir())
        self.assertTrue((base / "frontend").is_dir())

    def test_existing_items_are_kept_and_never_overwritten(self):
        base = ROOT / "parquinho2"
        (base / "backend/src").mkdir(parents=True)
        (base / "backend/src/app.js").write_text("meu código", encoding="utf-8")
        result = run_tool({"raiz": "parquinho2", "itens": ITENS}, approved=True)
        self.assertTrue(result.ok, result.output)
        self.assertIn("Já existiam: 3", result.output)  # backend, src e app.js
        self.assertEqual((base / "backend/src/app.js").read_text(encoding="utf-8"), "meu código")
        tool, parsed = tools.prepare("criar_estrutura", {"raiz": "parquinho2", "itens": ITENS}, ADMIN_CTX)
        with self.assertRaisesRegex(ToolError, "Nada a criar"):
            tools.describe(tool, parsed)

    def test_tolerates_items_copied_from_a_drawn_tree(self):
        result = run_tool({"raiz": "parquinho3", "itens": ["├── src/", "│   └── main.py", "└── README.md"]},
                          approved=True)
        self.assertTrue(result.ok, result.output)
        self.assertTrue((ROOT / "parquinho3/main.py").is_file())  # cada item é relativo à raiz
        self.assertTrue((ROOT / "parquinho3/src").is_dir())

    def test_rejects_escapes_conflicts_and_common_accounts(self):
        # "/etc/x" não é recusado: como no resto do sandbox, a barra inicial fica dentro da raiz.
        for itens in (["../fora.txt"], ["a/../../b"], ["C:/Windows/x"], [".env"], ["x/.ssh/id_rsa"]):
            with self.subTest(itens=itens):
                self.assertFalse(run_tool({"raiz": "parquinho4", "itens": itens}, approved=True).ok)
        self.assertFalse(run_tool({"raiz": "parquinho4", "itens": ["a/", "a"]}, approved=True).ok)
        self.assertFalse(run_tool({"raiz": "../fora", "itens": ["a.txt"]}, approved=True).ok)
        self.assertFalse(run_tool({"raiz": "parquinho4", "itens": ["a.txt"]}, approved=True, context=USER_CTX).ok)
        self.assertFalse((ROOT / "parquinho4").exists())

    def test_one_call_one_confirmation_in_the_agent(self):
        requests = []

        def fake_ollama(request):
            requests.append(json.loads(request.content))
            if len(requests) == 1:
                call = {"function": {"name": "criar_estrutura", "arguments": {"raiz": "parquinho5", "itens": ITENS}}}
                chunk = {"message": {"role": "assistant", "content": "", "tool_calls": [call]}}
            else:
                chunk = {"message": {"role": "assistant", "content": "Estrutura criada, senhor."}}
            return httpx.Response(200, text=json.dumps(chunk))

        async def collect():
            events = []
            history = [{"role": "user", "content": "certo, agora crie la onde eu pedi, pode ser os arquivos vazios"}]
            async with httpx.AsyncClient(transport=httpx.MockTransport(fake_ollama)) as client:
                async for event in agent.run(client, history, ADMIN_CTX):
                    events.append(event)
                    if event["type"] == "confirm_request":
                        self.assertFalse((ROOT / "parquinho5").exists())
                        confirmations.resolve(event["id"], True)
            return events

        events = asyncio.run(collect())
        kinds = [e["type"] for e in events]
        self.assertEqual(kinds.count("confirm_request"), 1)
        self.assertTrue(events[kinds.index("tool_result")]["ok"])
        self.assertTrue((ROOT / "parquinho5/backend/src/utils/ollama.js").is_file())


class HonestyTest(unittest.TestCase):
    TREE = "Vou criar a estrutura na pasta Parquinho:\n```\nParquinho/\n├── backend/\n│   ├── src/\n│   └── package.json\n```"
    ACTIONS = ("criar_arquivo", "criar_pasta", "criar_estrutura")

    def test_order_after_a_short_confirmation(self):
        for request in ("certo, agora crie la onde eu pedi", "ok então crie a pasta X", "beleza, monte a estrutura"):
            with self.subTest(request=request):
                self.assertTrue(honesty.is_order(request))
        self.assertFalse(honesty.is_order("certo, entendi a ideia"))

    def test_drawing_the_tree_instead_of_creating_is_retried(self):
        msg = honesty.retry_message("certo, agora crie la onde eu pedi pra voce", self.TREE,
                                    attempted=False, acted=False, actions=self.ACTIONS)
        self.assertEqual(msg, honesty.RETRY_TREE)
        # Só pedindo para criar: mostrar uma árvore numa explicação passa.
        self.assertIsNone(honesty.retry_message("como fica a estrutura de um projeto node?", self.TREE,
                                                attempted=False, acted=False, actions=self.ACTIONS))
        # Pergunta de volta (em que pasta?) passa.
        self.assertIsNone(honesty.retry_message("crie essa estrutura", self.TREE + "\nEm qual pasta, senhor?",
                                                attempted=False, acted=False, actions=self.ACTIONS))
        # Depois de criar de verdade, mostrar a árvore é só o relato.
        self.assertIsNone(honesty.retry_message("crie essa estrutura", self.TREE,
                                                attempted=True, acted=True, actions=self.ACTIONS))


class HowToAnswerTest(unittest.TestCase):
    """Caso real: "crie uma pasta no parquinho…" respondido com um passo a passo do Explorador."""

    REQUEST = 'crie uma pasta no parquinho da distopia chamado "projeto teste 4"'
    HOW_TO = ('Entendido, senhor. Para criar a pasta, siga os passos abaixo:\n1. Abrir o Explorador de Arquivos: '
              'Primeiro, você precisa abrir o Explorador de Arquivos no seu computador.\n2. Navegar até a pasta')

    def run_agent(self, script, options):
        from app import modes

        requests = []

        def fake_ollama(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, text="\n".join(json.dumps(c) for c in script[len(requests) - 1]))

        async def go():
            async with httpx.AsyncClient(transport=httpx.MockTransport(fake_ollama)) as client:
                history = [{"role": "user", "content": self.REQUEST}]
                events = []
                async for event in agent.run(client, history, ADMIN_CTX, modes.resolve(*options)):
                    events.append(event)
                    if event["type"] == "confirm_request":  # o "usuário" recusa: nada é criado
                        confirmations.resolve(event["id"], False)
                return events

        return asyncio.run(go()), requests

    def test_cut_how_to_is_still_retried(self):
        cut = [{"message": {"role": "assistant", "content": self.HOW_TO}, "done": True, "done_reason": "length"}]
        call = [{"message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "criar_pasta", "arguments": {"caminho": "projeto teste 4"}}}]}}]
        after = [{"message": {"role": "assistant", "content": "Não autorizado, senhor."}}]
        events, requests = self.run_agent([cut, call, after], ("high", "resumo"))
        kinds = [e["type"] for e in events]
        self.assertIn("retract", kinds)
        self.assertIn("confirm_request", kinds)  # tentou de verdade na segunda vez
        self.assertIn("FAZER", requests[1]["messages"][-1]["content"])

    def test_low_effort_how_to_becomes_the_honest_answer(self):
        events, requests = self.run_agent([[{"message": {"role": "assistant", "content": self.HOW_TO}}]], ("low",))
        self.assertEqual(len(requests), 1)  # sem segunda chamada ao modelo
        self.assertEqual([e["type"] for e in events][-3:], ["retract", "token", "done"])
        self.assertEqual(events[-2]["text"], honesty.LOW_EFFORT_ANSWER)

    def test_low_effort_normal_answers_pass(self):
        events, _ = self.run_agent([[{"message": {"role": "assistant", "content": "Um poema curto, senhor."}}]],
                                   ("low",))
        self.assertNotIn("retract", [e["type"] for e in events])

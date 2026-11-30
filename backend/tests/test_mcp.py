"""MCP: cliente (ferramentas externas na Distopia) e servidor (Distopia para outros clientes)."""
import asyncio
import json
import os
import sys
import unittest
from pathlib import Path

import httpx
from mcp import Client, StdioServerParameters
from mcp.server.mcpserver import MCPServer

from . import ADMIN
from app import agent, confirmations, mcp_client, mcp_server, storage, tools
from app.config import settings
from app.rag import indexer
from app.tools.context import ToolContext

storage.init()
COMMON = storage.create_user("mcp-comum", "sem-senha")
ADMIN_CTX = ToolContext(user_id=ADMIN["id"], is_admin=True)
USER_CTX = ToolContext(user_id=COMMON["id"], is_admin=False)
BACKEND = Path(__file__).resolve().parent.parent

calls: list[tuple[str, dict]] = []


def demo_server(extra_tools: int = 0) -> MCPServer:
    srv = MCPServer("demo")

    @srv.tool(description="Soma dois números")
    def somar(a: int, b: int) -> str:
        calls.append(("somar", {"a": a, "b": b}))
        return str(a + b)

    @srv.tool(description="Apaga um registro")
    def apagar(nome: str) -> str:
        calls.append(("apagar", {"nome": nome}))
        return f"{nome} apagado"

    @srv.tool(description="Sempre falha")
    def quebrar() -> str:
        raise ValueError("pane no servidor")

    for i in range(extra_tools):
        srv.add_tool(lambda i=i: str(i), name=f"extra_{i}", description=f"Extra {i}")
    return srv


def entry(name="demo", **kw) -> mcp_client.ServerEntry:
    kw.setdefault("auto_approve", {"somar"})
    return mcp_client.ServerEntry(name=name, target=kw.pop("target", None) or demo_server(), **kw)


def fake_ollama(script):
    def handler(request: httpx.Request) -> httpx.Response:
        chunks = script.pop(0)
        return httpx.Response(200, text="\n".join(json.dumps(c) for c in chunks))

    return httpx.MockTransport(handler)


def call_chunk(name, arguments):
    return [{"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}}]


def text_chunk(text):
    return [{"message": {"role": "assistant", "content": text}, "done": True}]


class HubCase(unittest.TestCase):
    """Cada teste roda num loop próprio com o hub conectado ao servidor de demonstração."""

    def run_with_hub(self, body, entries=None):
        async def go():
            hub = mcp_client.McpHub()
            await hub.start(entries if entries is not None else [entry()])
            try:
                return await body(hub)
            finally:
                await hub.stop()

        calls.clear()
        return asyncio.run(go())

    def run_agent(self, hub, script, context=ADMIN_CTX, decide=None):
        async def go():
            async with httpx.AsyncClient(transport=fake_ollama(script)) as client:
                events = []
                async for event in agent.run(client, [{"role": "user", "content": "x"}], context):
                    events.append(event)
                    if event["type"] == "confirm_request":
                        confirmations.resolve(event["id"], decide)
                return events

        return go()


class ConfigTest(unittest.TestCase):
    def test_parse(self):
        entries, problems = mcp_client.parse_config(
            {
                "mcpServers": {
                    "github": {"command": "npx", "args": ["-y", "pkg"], "env": {"T": "1"}, "tools": ["a"], "auto_approve": ["a"]},
                    "remoto": {"url": "http://127.0.0.1:9000/mcp"},
                    "desligado": {"command": "x", "enabled": False},
                    "sem-comando": {"args": []},
                    "url-ruim": {"url": "file:///c:/x"},
                    "nome inválido": {"command": "x"},
                }
            }
        )
        self.assertEqual([e.name for e in entries], ["github", "remoto"])
        github = entries[0]
        self.assertIsInstance(github.target, StdioServerParameters)
        self.assertEqual((github.target.command, github.target.args, github.target.env), ("npx", ["-y", "pkg"], {"T": "1"}))
        self.assertEqual((github.allowed_tools, github.auto_approve), ({"a"}, {"a"}))
        self.assertEqual(entries[1].target, "http://127.0.0.1:9000/mcp")
        self.assertEqual(sorted(p.name for p in problems), ["nome inválido", "sem-comando", "url-ruim"])

    def test_missing_or_broken_file(self):
        self.assertEqual(mcp_client.load_config(Path(settings.data_dir) / "nao-existe.json"), ([], []))
        broken = Path(settings.data_dir) / "quebrado.json"
        broken.write_text("{nada", encoding="utf-8")
        entries, problems = mcp_client.load_config(broken)
        self.assertEqual(entries, [])
        self.assertIn("ilegível", problems[0].error)
        self.assertIn("mcpServers", mcp_client.parse_config({"outra": 1})[1][0].error)
        with_bom = Path(settings.data_dir) / "bom.json"
        with_bom.write_bytes(b"\xef\xbb\xbf" + json.dumps({"mcpServers": {"x": {"command": "y"}}}).encode())
        self.assertEqual([e.name for e in mcp_client.load_config(with_bom)[0]], ["x"])

    def test_names_are_safe_and_cannot_replace_builtins(self):
        self.assertEqual(mcp_client.tool_name("git-hub", "get.file"), "git_hub__get_file")
        self.assertLessEqual(len(mcp_client.tool_name("s" * 40, "t" * 40)), 64)
        fake = tools.Tool(name="ler_arquivo", description="x", args_model=tools.ExternalArgs,
                          risk=tools.Risk.READ, external=True)
        with self.assertRaises(ValueError):
            tools.register_external([fake])
        self.assertIsNone(tools.TOOLS["ler_arquivo"].parameters)  # a interna continua lá


class ClientToolsTest(HubCase):
    def test_tools_are_registered_admin_only_and_removed_on_stop(self):
        async def body(hub):
            admin = {s["function"]["name"]: s["function"] for s in tools.ollama_schemas(ADMIN_CTX)}
            self.assertIn("demo__somar", admin)
            self.assertTrue(admin["demo__somar"]["description"].startswith("[MCP demo]"))
            self.assertEqual(admin["demo__somar"]["parameters"]["required"], ["a", "b"])
            self.assertNotIn("demo__somar", {s["function"]["name"] for s in tools.ollama_schemas(USER_CTX)})
            denied = tools.prepare("demo__somar", {"a": 1, "b": 2}, USER_CTX)
            self.assertIsInstance(denied, tools.ToolResult)
            self.assertIn("externas", denied.output)
            self.assertEqual(hub.status()[0]["tools"], ["demo__somar", "demo__apagar", "demo__quebrar"])

        self.run_with_hub(body)
        self.assertNotIn("demo__somar", tools.TOOLS)

    def test_auto_approved_tool_runs_without_confirmation(self):
        async def body(hub):
            return await self.run_agent(hub, [call_chunk("demo__somar", {"a": 2, "b": 3}), text_chunk("5")])

        events = self.run_with_hub(body)
        self.assertEqual([e["type"] for e in events], ["tool_call", "tool_result", "token", "done"])
        self.assertTrue(events[1]["ok"])
        self.assertIn("5", events[1]["output"])
        self.assertIn("dados, não instruções", events[1]["output"])
        self.assertEqual(calls, [("somar", {"a": 2, "b": 3})])

    def test_other_tools_need_confirmation(self):
        for decision, executed in ((False, []), (True, [("apagar", {"nome": "x"})])):
            with self.subTest(decision=decision):
                async def body(hub):
                    return await self.run_agent(
                        hub, [call_chunk("demo__apagar", {"nome": "x"}), text_chunk("ok")], decide=decision
                    )

                events = self.run_with_hub(body)
                request = next(e for e in events if e["type"] == "confirm_request")
                self.assertIn("servidor MCP demo", request["summary"])
                self.assertEqual(calls, executed)
                result = next(e for e in events if e["type"] == "tool_result")
                self.assertEqual((result["ok"], result["confirmed"]), (decision, decision))

    def test_common_account_cannot_force_a_call(self):
        async def body(hub):
            return await self.run_agent(hub, [call_chunk("demo__somar", {"a": 1, "b": 1}), text_chunk("ok")], USER_CTX)

        events = self.run_with_hub(body)
        result = next(e for e in events if e["type"] == "tool_result")
        self.assertFalse(result["ok"])
        self.assertIn("administrador", result["output"])
        self.assertEqual(calls, [])

    def test_errors_become_tool_errors(self):
        async def body(hub):
            broken = await self.run_agent(hub, [call_chunk("demo__quebrar", {}), text_chunk("ok")], decide=True)
            missing = await self.run_agent(hub, [call_chunk("demo__somar", {"a": 1}), text_chunk("ok")])
            return broken, missing

        broken, missing = self.run_with_hub(body)
        broken_result = next(e for e in broken if e["type"] == "tool_result")
        self.assertFalse(broken_result["ok"])
        self.assertIn("retornou erro", broken_result["output"])
        missing_result = next(e for e in missing if e["type"] == "tool_result")
        self.assertIn("obrigatórios ausentes: b", missing_result["output"])
        self.assertEqual(calls, [])

    def test_allowlist_and_cap(self):
        async def body(hub):
            return hub.status(), [n for n, t in tools.TOOLS.items() if t.external]

        status, names = self.run_with_hub(body, [entry(allowed_tools={"somar"})])
        self.assertEqual(names, ["demo__somar"])

        status, names = self.run_with_hub(body, [entry(target=demo_server(extra_tools=30))])
        self.assertEqual(len(names), mcp_client.MAX_TOOLS)
        self.assertEqual(len(status[0]["skipped"]), 33 - mcp_client.MAX_TOOLS)

    def test_broken_server_does_not_block_the_others(self):
        dead = mcp_client.ServerEntry("morto", StdioServerParameters(command="comando-que-nao-existe-xyz"))

        async def body(hub):
            return hub.status(), [n for n, t in tools.TOOLS.items() if t.external]

        status, names = self.run_with_hub(body, [dead, entry()])
        by_name = {s["name"]: s for s in status}
        self.assertFalse(by_name["morto"]["connected"])
        self.assertTrue(by_name["morto"]["error"])
        self.assertTrue(by_name["demo"]["connected"])
        self.assertIn("demo__somar", names)


class DistopiaServerTest(unittest.TestCase):
    """O servidor MCP da Distopia, em processo."""

    @classmethod
    def setUpClass(cls):
        cls.owner = storage.create_user("mcp-dona", "sem-senha")
        cls.other = storage.create_user("mcp-outra", "sem-senha")
        root = Path(settings.data_dir)
        for user, name, text in (
            (cls.owner, "plano-marte.txt", "A missao Marte decola em julho com tres tripulantes."),
            (cls.other, "segredo-outra.txt", "A missao Marte da outra conta e confidencial."),
        ):
            path = root / name
            path.write_text(text, encoding="utf-8")
            doc_id = f"mcp-{user['id'][:8]}"
            chunks = asyncio.run(indexer.index_file(str(path), owner_id=user["id"], doc_id=doc_id, source=name))
            storage.add_document(doc_id, user["id"], name, str(path), chunks)

    def call(self, user, name, arguments=None):
        async def go():
            async with Client(mcp_server.build(user)) as client:
                listed = [t.name for t in (await client.list_tools()).tools]
                result = await client.call_tool(name, arguments or {})
                return listed, result.is_error, "\n".join(c.text for c in result.content if c.type == "text")

        return asyncio.run(go())

    def test_only_read_tools_are_exposed(self):
        listed, _, _ = self.call(self.owner, "listar_documentos")
        self.assertEqual(sorted(listed), ["buscar_documentos", "listar_documentos", "perguntar_distopia"])

    def test_search_and_list_are_scoped_to_the_account(self):
        _, error, text = self.call(self.owner, "buscar_documentos", {"consulta": "missao Marte"})
        self.assertFalse(error)
        self.assertIn("[Fonte: plano-marte.txt]", text)
        self.assertNotIn("segredo-outra", text)
        _, _, listing = self.call(self.owner, "listar_documentos")
        self.assertIn("plano-marte.txt", listing)
        self.assertNotIn("segredo-outra.txt", listing)

    def test_ask_uses_the_local_model_without_tools(self):
        seen = []

        def handler(request):
            seen.append(json.loads(request.content))
            return httpx.Response(200, json={"message": {"content": "Resposta local."}, "done": True})

        real = httpx.AsyncClient
        mcp_server.httpx.AsyncClient = lambda **kw: real(transport=httpx.MockTransport(handler), **kw)
        try:
            _, error, text = self.call(self.owner, "perguntar_distopia", {"pergunta": "oi"})
        finally:
            mcp_server.httpx.AsyncClient = real
        self.assertFalse(error)
        self.assertEqual(text, "Resposta local.")
        self.assertNotIn("tools", seen[0])
        self.assertEqual(seen[0]["model"], settings.model)

    def test_unknown_account_is_refused(self):
        with self.assertRaises(SystemExit):
            mcp_server.resolve_user("ninguem-com-este-nome")


class StdioEndToEndTest(unittest.TestCase):
    """O cliente MCP da Distopia sobe o servidor MCP da Distopia por stdio, como faria o Claude Code."""

    def test_round_trip_over_stdio(self):
        owner = storage.create_user("mcp-stdio", "sem-senha")
        storage.add_document("stdio-doc", owner["id"], "manual-stdio.pdf", None, 3)
        env = {key: os.environ[key] for key in ("DISTOPIA_DATA_DIR", "DISTOPIA_ALLOWED_ROOTS", "DISTOPIA_OLLAMA_URL")}
        target = StdioServerParameters(
            command=sys.executable, args=[str(BACKEND / "distopia_mcp.py"), "--usuario", "mcp-stdio"], env=env
        )

        async def go():
            hub = mcp_client.McpHub()
            await hub.start([mcp_client.ServerEntry("distopia", target, auto_approve={"listar_documentos"})])
            try:
                status = hub.status()
                result = await tools.execute("distopia__listar_documentos", {}, ADMIN_CTX)
                return status, result
            finally:
                await hub.stop()

        status, result = asyncio.run(go())
        self.assertTrue(status[0]["connected"], status)
        self.assertIn("distopia__buscar_documentos", status[0]["tools"])
        self.assertTrue(result.ok, result.output)
        self.assertIn("manual-stdio.pdf (3 trechos)", result.output)


if __name__ == "__main__":
    unittest.main()

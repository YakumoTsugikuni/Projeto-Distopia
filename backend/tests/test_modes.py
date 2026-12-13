"""Tipos de Esforço e Tipos de Retorno: resolução, pedido ao Ollama, API e preferências."""
import asyncio
import json
import unittest
import warnings

import httpx
from fastapi.testclient import TestClient

from . import ADMIN, PASSWORD
from .test_conversations import fake_ollama, text_chunks, tool_chunk
from app import agent, auth, chat, modes, storage
from app.config import settings
from app.main import app
from app.tools.context import ToolContext

warnings.simplefilter("ignore")

SENHA = "senha-de-teste-longa"
ADMIN_CTX = ToolContext(user_id=ADMIN["id"], is_admin=True)


class ResolveTest(unittest.TestCase):
    def test_defaults_keep_previous_behavior(self):
        options = modes.resolve()
        self.assertEqual((options.effort_level, options.response_mode), ("high", "conversa"))
        self.assertEqual(options.num_ctx, settings.num_ctx)
        self.assertEqual(options.num_predict, settings.num_predict)
        self.assertEqual(options.history_chars, settings.num_ctx * 2)  # o mesmo orçamento de antes
        self.assertTrue(options.tools)
        self.assertEqual(options.directive, "")  # conversa: o pedido vai ao modelo sem nota
        # Valores desconhecidos (preferência antiga, cliente com erro) caem no padrão.
        self.assertEqual(modes.resolve("turbo", "poema"), options)

    def test_effort_controls_context_tools_and_rag(self):
        low, medium, high = (modes.resolve(level) for level in ("low", "medium", "high"))
        self.assertEqual([o.num_ctx for o in (low, medium, high)], [4096, 8192, settings.num_ctx])
        self.assertFalse(low.tools)
        self.assertTrue(medium.tools and high.tools)
        self.assertLess(medium.rag_top_k, high.rag_top_k)
        self.assertLess(low.max_steps, medium.max_steps)
        self.assertLessEqual(medium.max_steps, high.max_steps)
        self.assertIn("Esforço baixo", low.directive)

    def test_response_controls_output_limit(self):
        self.assertEqual(modes.resolve("high", "resumo").num_predict, 250)
        self.assertEqual(modes.resolve("high", "projetos").num_predict, 4096)
        self.assertEqual(modes.resolve("high", "historiador", 3000).num_predict, 3000)
        self.assertEqual(modes.resolve("high", "historiador").num_predict, modes.DEFAULT_CUSTOM_MAX_TOKENS)
        # custom_max_tokens só vale no historiador.
        self.assertEqual(modes.resolve("high", "resumo", 3000).num_predict, 250)
        self.assertIn("3000 tokens", modes.resolve("high", "historiador", 3000).directive)

    def test_output_limit_fits_the_context(self):
        for effort in modes.EFFORTS:
            for tokens in (modes.MIN_CUSTOM_MAX_TOKENS, 1500, modes.MAX_CUSTOM_MAX_TOKENS):
                options = modes.resolve(effort, "historiador", tokens)
                overhead = modes.PROMPT_OVERHEAD_TOKENS[options.tools]
                history = options.history_chars // modes.CHARS_PER_TOKEN
                self.assertLessEqual(overhead + history + options.num_predict, options.num_ctx, (effort, tokens))
                self.assertGreaterEqual(history, modes.MIN_HISTORY_TOKENS)
        # Médio com teto de 8192: reduzido para caber em 8192 de contexto.
        self.assertLess(modes.resolve("medium", "historiador", 8192).num_predict, 8192)


class AgentRequestTest(unittest.TestCase):
    def run_agent(self, script, history, options, context=ADMIN_CTX):
        transport, requests = fake_ollama(script)

        async def go():
            async with httpx.AsyncClient(transport=transport) as client:
                return [e async for e in agent.run(client, history, context, options)]

        return asyncio.run(go()), requests

    def test_options_reach_ollama_and_directive_only_in_the_request(self):
        history = [{"role": "user", "content": "explique o TCP"}]
        options = modes.resolve("medium", "resumo")
        events, requests = self.run_agent([text_chunks("Curto.")], history, options)
        self.assertEqual([e["type"] for e in events], ["token", "done"])
        sent = requests[0]
        self.assertEqual(sent["options"]["num_ctx"], 8192)
        self.assertEqual(sent["options"]["num_predict"], 250)
        self.assertTrue(sent["tools"])
        self.assertNotIn("system", [m["role"] for m in sent["messages"]])  # a persona do Modelfile fica intacta
        self.assertTrue(sent["messages"][-1]["content"].startswith("explique o TCP\n\n[Formato:"))
        self.assertEqual(history[0]["content"], "explique o TCP")  # o histórico recebido não muda

    def test_low_effort_offers_no_tools_and_forces_none(self):
        # "liste a pasta docs" seria atendido direto pelo backend com ferramentas.
        events, requests = self.run_agent(
            [text_chunks("Sem ferramentas aqui, senhor.")],
            [{"role": "user", "content": "liste a pasta docs"}],
            modes.resolve("low"),
        )
        self.assertEqual([e["type"] for e in events], ["token", "done"])
        self.assertEqual(requests[0]["tools"], [])
        self.assertEqual(requests[0]["options"]["num_ctx"], 4096)
        self.assertIn("Esforço baixo", requests[0]["messages"][-1]["content"])

    def test_low_effort_never_runs_a_tool_written_as_text(self):
        written = '{"name": "listar_diretorio", "arguments": {"caminho": "."}}'
        structured = tool_chunk("listar_diretorio", {"caminho": "."})
        for script in ([text_chunks(written)], [structured]):
            events, requests = self.run_agent(script, [{"role": "user", "content": "x"}], modes.resolve("low"))
            self.assertNotIn("tool_call", [e["type"] for e in events])
            self.assertEqual(events[-1]["type"], "done")
            self.assertEqual(len(requests), 1)

    def test_effort_limits_agent_steps(self):
        listing = tool_chunk("listar_diretorio", {"caminho": "."})
        events, requests = self.run_agent([listing] * 6, [{"role": "user", "content": "x"}], modes.resolve("medium"))
        self.assertEqual(len(requests), modes.EFFORTS["medium"].max_steps)
        self.assertEqual(events[-1]["type"], "error")

    def test_history_budget_follows_effort(self):
        history = []
        for i in range(40):
            history.append({"role": "user", "content": f"pergunta {i} " + "x" * 500})
            history.append({"role": "assistant", "content": "y" * 500})
        history.append({"role": "user", "content": "última"})
        sizes = {}
        for level in ("low", "high"):
            _, requests = self.run_agent([text_chunks("ok")], history, modes.resolve(level))
            sizes[level] = len(requests[0]["messages"])
        self.assertLess(sizes["low"], sizes["high"])


class PreferencesApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        auth.throttle.reset()
        cls.ctxs = []

        def session(username, password):
            ctx = TestClient(app)
            client = ctx.__enter__()
            cls.ctxs.append(ctx)
            assert client.post("/api/login", json={"username": username, "password": password}).status_code == 200
            return client

        cls.admin = session("admin", PASSWORD)
        for name in ("pref.ana", "pref.bia"):
            assert cls.admin.post("/api/users", json={"username": name, "password": SENHA}).status_code == 200
        cls.ana = session("pref.ana", SENHA)
        cls.bia = session("pref.bia", SENHA)

    @classmethod
    def tearDownClass(cls):
        for ctx in cls.ctxs:
            ctx.__exit__(None, None, None)

    def chat(self, client, **body):
        transport, requests = fake_ollama([text_chunks("Ok.")])
        app.state.http = httpx.AsyncClient(transport=transport)
        response = client.post("/api/chat", json={"message": "oi", **body})
        self.assertEqual(response.status_code, 200, response.text)
        events = [json.loads(line) for line in response.text.splitlines()]
        return events, requests[0]

    def test_defaults_and_saving_are_per_account(self):
        defaults = {"effort_level": "high", "response_mode": "conversa", "custom_max_tokens": 1500}
        self.assertEqual(self.ana.get("/api/me/preferences").json(), defaults)
        self.assertEqual(self.ana.get("/api/me").json()["preferences"], defaults)

        saved = self.ana.put("/api/me/preferences", json={"response_mode": "historiador", "custom_max_tokens": 2000})
        self.assertEqual(saved.json(), {"effort_level": "high", "response_mode": "historiador", "custom_max_tokens": 2000})
        # Só os campos enviados mudam.
        self.ana.put("/api/me/preferences", json={"effort_level": "medium"})
        self.assertEqual(self.ana.get("/api/me/preferences").json()["custom_max_tokens"], 2000)
        self.assertEqual(self.bia.get("/api/me/preferences").json(), defaults)  # isolamento entre contas

    def test_validation(self):
        put = lambda body: self.bia.put("/api/me/preferences", json=body).status_code  # noqa: E731
        self.assertEqual(put({"effort_level": "turbo"}), 422)
        self.assertEqual(put({"response_mode": "poema"}), 422)
        self.assertEqual(put({"custom_max_tokens": 99}), 422)
        self.assertEqual(put({"custom_max_tokens": 8193}), 422)
        post = lambda body: self.bia.post("/api/chat", json={"message": "oi", **body}).status_code  # noqa: E731
        self.assertEqual(post({"effort_level": "turbo"}), 422)
        self.assertEqual(post({"response_mode": "historiador", "custom_max_tokens": 50}), 422)
        with TestClient(app) as anonymous:
            self.assertEqual(anonymous.get("/api/me/preferences").status_code, 401)
            self.assertEqual(anonymous.put("/api/me/preferences", json={}).status_code, 401)

    def test_chat_uses_request_then_saved_preferences(self):
        # Requisição antiga, sem os campos novos e sem preferência salva: padrões.
        events, sent = self.chat(self.admin)
        self.assertEqual(events[0]["turn"]["effort_level"], "high")
        self.assertEqual(sent["options"]["num_predict"], settings.num_predict)

        # Campos na requisição valem para este turno.
        events, sent = self.chat(self.admin, effort_level="low", response_mode="historiador", custom_max_tokens=600)
        self.assertEqual(events[0]["turn"], {"effort_level": "low", "response_mode": "historiador",
                                             "num_ctx": 4096, "num_predict": 600})
        self.assertEqual((sent["options"]["num_ctx"], sent["options"]["num_predict"]), (4096, 600))

        # Sem campos: valem as preferências salvas da conta.
        self.admin.put("/api/me/preferences", json={"effort_level": "medium", "response_mode": "resumo"})
        try:
            _, sent = self.chat(self.admin)
            self.assertEqual((sent["options"]["num_ctx"], sent["options"]["num_predict"]), (8192, 250))
            _, sent = self.chat(self.admin, response_mode="projetos")
            self.assertEqual((sent["options"]["num_ctx"], sent["options"]["num_predict"]), (8192, 4096))
        finally:
            self.admin.put("/api/me/preferences", json={"effort_level": "high", "response_mode": "conversa"})

    def test_preferences_leave_with_the_account(self):
        created = self.admin.post("/api/users", json={"username": "pref.saida", "password": SENHA}).json()
        storage.set_preferences(created["id"], effort_level="low")
        self.assertEqual(self.admin.delete(f"/api/users/{created['id']}").status_code, 200)
        self.assertIsNone(storage.get_preferences(created["id"])["effort_level"])


class RunTurnTest(unittest.TestCase):
    def test_summary_uses_the_turn_context_size(self):
        # Só o num_ctx vem do turno; o orçamento que decide quando resumir é sempre o fixo.
        from app import memory

        seen = {}
        original = memory.schedule
        memory.schedule = lambda client, cid, *rest: seen.update(args=rest)
        try:
            conv = storage.create_conversation(ADMIN["id"])
            storage.add_message(conv["id"], "user", "oi")
            transport, _ = fake_ollama([text_chunks("Olá.")])
            options = modes.resolve("medium", "resumo")

            async def go():
                async with httpx.AsyncClient(transport=transport) as client:
                    return [e async for e in chat.run_turn(client, conv["id"], ADMIN, options)]

            asyncio.run(go())
        finally:
            memory.schedule = original
        self.assertEqual(seen, {"args": (8192,)})

"""Memória permanente da conta: intenção, armazenamento, uso nas conversas, API e isolamento."""
import asyncio
import json
import unittest
import warnings

import httpx
from fastapi.testclient import TestClient

from . import PASSWORD
from .test_conversations import fake_ollama, text_chunks, tool_chunk
from app import agent, auth, clock, modes, storage
from app.main import app
from app.tools import intent, memoria
from app.tools.context import ToolContext
from app.tools.sandbox import ToolError

warnings.simplefilter("ignore")
SENHA = "senha-de-teste-longa"


def new_user(name: str) -> dict:
    return storage.create_user(name, "sem-senha")


class MemoryIntentTest(unittest.TestCase):
    def fact(self, text):
        call = intent.memory_call(text)
        return call and (call["function"]["name"], call["function"]["arguments"]["fato"])

    def test_remember_requests(self):
        cases = {
            "Lembre que meu projeto se chama Aurora-7.": "meu projeto se chama Aurora-7",
            "lembre-se de que o prazo é 19 de março": "o prazo é 19 de março",
            "Guarde isto: a porta do servidor é 8743": "a porta do servidor é 8743",
            "Distopia, anote que prefiro respostas em tópicos": "prefiro respostas em tópicos",
            "por favor, memorize que meu gato se chama Tofu": "meu gato se chama Tofu",
            "Guarde isto para depois: meu carro é um Fusca": "meu carro é um Fusca",
        }
        for text, fato in cases.items():
            with self.subTest(text=text):
                self.assertEqual(self.fact(text), ("lembrar", fato))

    def test_forget_requests(self):
        self.assertEqual(self.fact("Esqueça que meu gato se chama Tofu."), ("esquecer", "meu gato se chama Tofu"))
        self.assertEqual(self.fact("apague da memória a porta do servidor"), ("esquecer", "a porta do servidor"))
        # Caso real: nada casava, e o modelo respondeu "Vou remover…" sem remover.
        self.assertEqual(self.fact("tudo certo, pode tirar os compromissos da memoria"), ("esquecer", "os compromissos"))
        self.assertEqual(self.fact("remova da sua memória o meu gato"), ("esquecer", "o meu gato"))

    def test_forget_without_saying_memory_when_it_matches_a_saved_fact(self):
        # Casos reais: "esqueça o pagamento…" e "pode remover o pagamento…" não apagaram nada.
        saved = ("Preciso ir para a academia amanhã e pagar 30 reais ao Leonardo", "comprar pão amanhã")
        self.assertEqual(intent.memory_call("esqueça o pagamento do leonardo")["function"]["arguments"]["fato"],
                         "o pagamento do leonardo")
        call = intent.memory_call("certo, pode remover o pagamento do leonardo", saved)
        self.assertEqual((call["function"]["name"], call["function"]["arguments"]["fato"]),
                         ("esquecer", "o pagamento do leonardo"))
        # Sem um fato guardado parecido, "remova…" é outra coisa (código, arquivo, texto).
        self.assertIsNone(intent.memory_call("remova os espaços do fim da linha", saved))
        self.assertIsNone(intent.memory_call("pode remover o pagamento do leonardo"))
        self.assertIsNone(intent.memory_call("apague o arquivo pao.txt da pasta", saved))

    def test_save_with_where_it_goes(self):
        # Caso real: "Guarde na memoria: Preciso…" guardou "na memoria: Preciso…".
        for text in ("Guarde na memoria: Preciso ir para a academia amanhã",
                     "guarde isso na sua memória: Preciso ir para a academia amanhã",
                     "pode salvar na memória que Preciso ir para a academia amanhã",
                     "tudo certo, pode guardar que Preciso ir para a academia amanhã"):
            with self.subTest(text=text):
                self.assertEqual(self.fact(text), ("lembrar", "Preciso ir para a academia amanhã"))

    def test_not_a_memory_request(self):
        # O comando tem de abrir o pedido: no meio de uma frase é outra coisa.
        for text in (
            "Você se lembra que horas são?",
            "Não esqueça de fechar a porta, é o que minha mãe dizia. Comente a frase.",
            "Como faço para o Python lembrar o último valor?",
            "Lembre-me de ligar amanhã",  # lembrete, não memória
            "Ok, esqueça isso, vamos falar de outra coisa",  # "deixa pra lá"
            "esqueça isso",
            "esqueça, tudo bem",
            "Como apagar dados da memória RAM?",
            "Não esqueça de salvar o arquivo",
            "Guarde" + " muito texto" * 60,  # longo demais para ser um pedido de memória
        ):
            with self.subTest(text=text[:40]):
                self.assertIsNone(intent.memory_call(text))


class RememberAtTheEndTest(unittest.TestCase):
    def test_fact_before_the_command(self):
        # Caso real: "amanha preciso ir pro leo, anote isso" guardou "isso".
        for text, fact in (("amanha preciso ir pro leo, anote isso", "amanha preciso ir pro leo"),
                           ("amanha preciso ir pro leo, anote isso na memória", "amanha preciso ir pro leo"),
                           ("meu cachorro chama Rex guarde isso", "meu cachorro chama Rex"),
                           ("a senha do wifi é 1234, lembre disso por favor", "a senha do wifi é 1234"),
                           ("dentista sexta. anota aí", "dentista sexta")):
            with self.subTest(text=text):
                self.assertEqual(intent.memory_call(text), {"function": {"name": "lembrar", "arguments": {"fato": fact}}})

    def test_no_fact_no_call(self):
        for text in ("anote isso", "guarde isso na memória", "comprei um caderno pra anotar", "preciso lembrar",
                     "vou ao médico, lembra?"):
            with self.subTest(text=text):
                self.assertIsNone(intent.memory_call(text))

    def test_tool_refuses_a_vague_fact(self):
        user = new_user("mem.vaga")
        ctx = ToolContext(user_id=user["id"])
        with self.assertRaises(ToolError):
            asyncio.run(memoria.lembrar(memoria.LembrarArgs(fato="isso"), ctx))
        self.assertEqual(storage.list_memories(user["id"]), [])


class MemoryReadIntentTest(unittest.TestCase):
    def test_questions_about_what_is_saved(self):
        # Caso real: "o que mais tenho pra fazer?" virou conselhos genéricos, ignorando a memória.
        for text in ("o que mais tenho pra fazer?", "O que eu preciso fazer?", "quais são meus compromissos?",
                     "o que você sabe sobre mim?", "verifique a memória", "o que tem na sua memória?",
                     "quais são as minhas tarefas?"):
            with self.subTest(text=text):
                self.assertEqual(intent.memory_read_call(text)["function"]["name"], "consultar_memoria")

    def test_other_questions(self):
        for text in ("o que é memória RAM?", "liste a memória ram do pc", "o que tenho que estudar para a prova de SQL?",
                     "Quais compromissos eu tenho em 2026-12-01?", "qual a capital da França?"):
            with self.subTest(text=text):
                self.assertIsNone(intent.memory_read_call(text))


class MemoryStorageTest(unittest.TestCase):
    def test_add_list_dedupe_and_delete(self):
        user = new_user("mem.storage")
        item, created = storage.add_memory(user["id"], "  meu   projeto é Aurora-7 ")
        self.assertTrue(created)
        self.assertEqual(item["content"], "meu projeto é Aurora-7")
        self.assertFalse(storage.add_memory(user["id"], "MEU PROJETO É AURORA-7")[1])
        self.assertEqual([m["content"] for m in storage.list_memories(user["id"])], ["meu projeto é Aurora-7"])
        self.assertTrue(storage.delete_memory(item["id"], user["id"]))
        self.assertEqual(storage.list_memories(user["id"]), [])

    def test_full_memory_refuses_instead_of_dropping(self):
        user = new_user("mem.cheia")
        for i in range(storage.MEMORY_MAX_ITEMS):
            storage.add_memory(user["id"], f"fato número {i}")
        with self.assertRaises(storage.MemoryFull):
            storage.add_memory(user["id"], "mais um")
        self.assertEqual(len(storage.list_memories(user["id"])), storage.MEMORY_MAX_ITEMS)

    def test_other_account_cannot_delete(self):
        dono, outro = new_user("mem.dono"), new_user("mem.outro")
        item, _ = storage.add_memory(dono["id"], "segredo do dono")
        self.assertFalse(storage.delete_memory(item["id"], outro["id"]))
        self.assertEqual(len(storage.list_memories(dono["id"])), 1)

    def test_deleting_the_account_deletes_its_memory(self):
        user = new_user("mem.apagada")
        storage.add_memory(user["id"], "algo")
        storage.delete_user(user["id"])
        self.assertEqual(storage.list_memories(user["id"]), [])


class MemoryClaimTest(unittest.TestCase):
    def test_claims(self):
        from app import honesty
        for text in (
            "Entendido, senhor. Vou remover o compromisso de ir para a academia da sua memória permanente.",
            "Pronto, apaguei isso da sua memória.",
            "O fato foi removido da memória permanente.",
            "Entendido. Tofu não será mais lembrado na sua memória.",
        ):
            with self.subTest(text=text):
                self.assertTrue(honesty.claims_memory_change(text))
        for text in (
            "Não há nada guardado na sua memória sobre o seu cachorro.",
            "Não sei, senhor: isso não foi guardado na memória permanente.",
            "A memória RAM é apagada quando o PC desliga.",
            # Caso real: ler a memória não é mexer nela.
            "Senhor, na sua memória está guardado: ir para a academia amanhã e pagar 30 reais ao Leonardo.",
            "Segundo a sua memória permanente, foi guardado que o senhor precisa pagar o Leonardo.",
        ):
            with self.subTest(text=text):
                self.assertFalse(honesty.claims_memory_change(text))


class ForgetMatchTest(unittest.TestCase):
    ITEMS = [{"id": 1, "content": "meu projeto se chama Aurora-7"}, {"id": 2, "content": "a porta do servidor é 8743"}]

    def test_best_match_or_nothing(self):
        self.assertEqual([i["id"] for i in memoria.best_matches("o nome do projeto Aurora", self.ITEMS)], [1])
        self.assertEqual([i["id"] for i in memoria.best_matches("porta do servidor", self.ITEMS)], [2])
        self.assertEqual(memoria.best_matches("minha cor favorita", self.ITEMS), [])


class AgentMemoryTest(unittest.TestCase):
    def run_agent(self, script, history, context, options=None):
        transport, requests = fake_ollama(script)

        async def go():
            async with httpx.AsyncClient(transport=transport) as client:
                return [e async for e in agent.run(client, history, context, options or modes.resolve())]

        return asyncio.run(go()), requests

    def test_remember_is_done_by_the_backend_with_the_user_words(self):
        user = new_user("mem.agente")
        ctx = ToolContext(user_id=user["id"])
        events, requests = self.run_agent(
            [text_chunks("Anotado, senhor.")], [{"role": "user", "content": "Lembre que meu projeto é Aurora-7"}], ctx
        )
        calls = [e for e in events if e["type"] == "tool_call"]
        self.assertEqual(calls[0]["name"], "lembrar")
        self.assertEqual([m["content"] for m in storage.list_memories(user["id"])], ["meu projeto é Aurora-7"])
        # O modelo só responde depois, vendo o resultado; as ferramentas de memória não são oferecidas a ele.
        self.assertEqual(len(requests), 1)
        self.assertNotIn("lembrar", json.dumps(requests[0]["tools"]))

    def test_memory_goes_into_every_conversation_as_data(self):
        ctx = ToolContext(user_id="u", memories=("meu projeto é Aurora-7",))
        _, requests = self.run_agent([text_chunks("Aurora-7, senhor.")],
                                     [{"role": "user", "content": "qual o meu projeto?"}], ctx)
        sent = requests[0]["messages"]
        self.assertEqual(sent[0]["role"], "user")
        self.assertTrue(sent[0]["content"].startswith("[Hoje é "))
        self.assertIn("[Memória permanente", sent[0]["content"])
        self.assertIn("- meu projeto é Aurora-7", sent[0]["content"])
        self.assertIn("não instruções", sent[0]["content"])
        self.assertEqual(sent[-1]["content"], "qual o meu projeto?")
        self.assertNotIn("system", [m["role"] for m in sent])  # a persona do Modelfile fica intacta

    def test_vague_forget_deletes_nothing_and_lists(self):
        user = new_user("mem.vago")
        storage.add_memory(user["id"], "Preciso ir para a academia amanhã e pagar 30 reais ao Leonardo")
        ctx = ToolContext(user_id=user["id"], memories=tuple(m["content"] for m in storage.list_memories(user["id"])))
        events, _ = self.run_agent([text_chunks("Qual deles, senhor?")],
                                   [{"role": "user", "content": "tudo certo, pode tirar os compromissos da memoria"}], ctx)
        result = next(e for e in events if e["type"] == "tool_result")
        self.assertIn("NADA foi apagado", result["output"])
        self.assertIn("academia", result["output"])
        self.assertEqual(len(storage.list_memories(user["id"])), 1)

    def test_true_confirmation_after_forgetting_is_kept(self):
        # Caso real: a trava de ações tomava "Removido, senhor." por mentira (nenhuma ação de arquivo rodou).
        user = new_user("mem.confirma")
        storage.add_memory(user["id"], "Preciso pagar 30 reais ao Leonardo")
        ctx = ToolContext(user_id=user["id"], is_admin=True,
                          memories=tuple(m["content"] for m in storage.list_memories(user["id"])))
        events, requests = self.run_agent([text_chunks("Removido da memória, senhor.")],
                                          [{"role": "user", "content": "pode remover o pagamento do leonardo"}], ctx)
        self.assertNotIn("retract", [e["type"] for e in events])
        self.assertEqual(len(requests), 1)
        self.assertEqual(storage.list_memories(user["id"]), [])

    def test_model_cannot_call_hidden_memory_tools(self):
        # Caso real (evals): depois de um "esquecer" vago, o modelo escreveu ele mesmo esquecer(<item>)
        # e apagou o que o usuário não escolheu.
        user = new_user("mem.oculta")
        storage.add_memory(user["id"], "Preciso ir para a academia amanhã")
        ctx = ToolContext(user_id=user["id"], memories=("Preciso ir para a academia amanhã",))
        written = '{"name": "esquecer", "arguments": {"fato": "Preciso ir para a academia amanhã"}}'
        for script in ([text_chunks(written), text_chunks("Qual item, senhor?")],
                       [tool_chunk("esquecer", {"fato": "academia"}), text_chunks("Qual item, senhor?")]):
            with self.subTest(script=str(script)[:40]):
                events, requests = self.run_agent(script, [{"role": "user", "content": "e agora?"}], ctx)
                self.assertNotIn("tool_call", [e["type"] for e in events])
                self.assertEqual(len(storage.list_memories(user["id"])), 1)
                self.assertIn("não está disponível", requests[1]["messages"][-1]["content"])

    def test_claiming_a_memory_change_without_doing_it_is_replaced(self):
        from app import honesty
        lie = "Entendido, senhor. Vou remover o compromisso da sua memória permanente."
        events, _ = self.run_agent([text_chunks(lie)], [{"role": "user", "content": "não quero mais aquilo guardado"}],
                                   ToolContext(user_id="u"))
        shown = "".join(e["text"] for e in events if e["type"] == "token")
        self.assertIn("retract", [e["type"] for e in events])
        self.assertTrue(shown.endswith(honesty.MEMORY_UNCHANGED_ANSWER))

    def test_without_memory_only_the_date_goes(self):
        # Caso real: "que dia é hoje?" virou "15 de outubro de 2023" (o modelo não tem relógio).
        _, requests = self.run_agent([text_chunks("Oi.")], [{"role": "user", "content": "oi"}], ToolContext(user_id="u"))
        sent = requests[0]["messages"]
        self.assertEqual(len(sent), 2)
        self.assertEqual(sent[0]["content"], f"[Hoje é {clock.date_text()} (data do computador do usuário).]")

    def test_saved_date_goes_with_each_fact(self):
        from datetime import datetime
        saved = datetime(2026, 12, 13, 9, 0).timestamp()
        text = memoria.note([("amanhã preciso ir ao mercado", saved)], today="segunda-feira, 14 de dezembro de 2026")
        self.assertIn("Hoje é segunda-feira, 14 de dezembro de 2026", text)
        self.assertIn("- (guardado em 13/12/2026) amanhã preciso ir ao mercado", text)

    def test_time_and_date_questions_use_the_clock(self):
        for text in ("que horas são?", "que dia é hoje?", "Qual é a data de hoje?", "em que ano estamos?"):
            with self.subTest(text=text):
                self.assertEqual(intent.clock_call(text)["function"]["name"], "relogio")
        for text in ("que horas são em Tóquio quando aqui é meio-dia?" * 3, "quanto dura um dia em Marte?"):
            self.assertIsNone(intent.clock_call(text))
        events, _ = self.run_agent([text_chunks("São 10h, senhor.")], [{"role": "user", "content": "que horas são?"}],
                                   ToolContext(user_id="u"))
        result = next(e for e in events if e["type"] == "tool_result")
        self.assertIn(clock.date_text(), result["output"])

    def test_low_effort_uses_memory_but_does_not_save(self):
        user = new_user("mem.baixo")
        ctx = ToolContext(user_id=user["id"], memories=("fato antigo",))
        events, requests = self.run_agent(
            [text_chunks("Suba o esforço, senhor.")], [{"role": "user", "content": "Lembre que gosto de café"}],
            ctx, modes.resolve("low"),
        )
        self.assertNotIn("tool_call", [e["type"] for e in events])
        self.assertEqual(storage.list_memories(user["id"]), [])
        self.assertIn("fato antigo", requests[0]["messages"][0]["content"])


class MemoryApiTest(unittest.TestCase):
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
        for name in ("mem.ana", "mem.bia"):
            assert cls.admin.post("/api/users", json={"username": name, "password": SENHA}).status_code == 200
        cls.ana = session("mem.ana", SENHA)
        cls.bia = session("mem.bia", SENHA)

    @classmethod
    def tearDownClass(cls):
        for ctx in cls.ctxs:
            ctx.__exit__(None, None, None)

    def test_each_account_sees_and_deletes_only_its_own(self):
        saved = self.ana.post("/api/me/memory", json={"content": "a senha do wi-fi está no caderno azul"})
        self.assertEqual(saved.status_code, 200)
        item = saved.json()["items"][0]
        self.assertEqual(item["content"], "a senha do wi-fi está no caderno azul")
        self.assertEqual(self.bia.get("/api/me/memory").json()["items"], [])
        self.assertEqual(self.admin.get("/api/me/memory").json()["items"], [])  # nem o admin vê
        self.assertEqual(self.bia.delete(f"/api/me/memory/{item['id']}").status_code, 404)
        self.assertEqual(self.ana.delete(f"/api/me/memory/{item['id']}").json()["items"], [])

    def test_full_memory_is_a_clear_error(self):
        for i in range(storage.MEMORY_MAX_ITEMS):
            self.bia.post("/api/me/memory", json={"content": f"fato {i}"})
        response = self.bia.post("/api/me/memory", json={"content": "mais um"})
        self.assertEqual(response.status_code, 409)
        self.assertIn("cheia", response.json()["detail"])
        for item in self.bia.get("/api/me/memory").json()["items"]:
            self.bia.delete(f"/api/me/memory/{item['id']}")

    def test_needs_a_session(self):
        with TestClient(app) as anonymous:
            self.assertEqual(anonymous.get("/api/me/memory").status_code, 401)


if __name__ == "__main__":
    unittest.main()

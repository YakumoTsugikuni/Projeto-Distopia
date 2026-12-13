import asyncio
import json
import unittest

import httpx

from app import agent, honesty
from app.tools.context import ToolContext

ADMIN_CTX = ToolContext(user_id="admin-de-teste", is_admin=True)


class RetryMessageTest(unittest.TestCase):
    def test_claim_without_any_action(self):
        msg = honesty.retry_message("Aplique um material vermelho no Cube.", "Material vermelho aplicado com sucesso.",
                                    attempted=False, acted=False)
        self.assertEqual(msg, honesty.RETRY_NOT_CALLED)

    def test_claim_after_denied_action(self):
        for answer in ("O arquivo lembrete.txt foi criado.", "Criei o compromisso, senhor."):
            with self.subTest(answer=answer):
                msg = honesty.retry_message("crie o arquivo lembrete.txt", answer, attempted=True, acted=False)
                self.assertEqual(msg, honesty.RETRY_DONE)

    def test_explaining_instead_of_doing(self):
        answer = "Para movê-lo, você pode fazer isso manualmente ou com um script:\n```python\nobj.location.z += 2\n```"
        msg = honesty.retry_message("Mova o Cube 2 metros para cima.", answer, attempted=False, acted=False)
        self.assertEqual(msg, honesty.RETRY_HOW_TO)

    def test_false_refusal_when_a_tool_exists(self):
        # Caso real: a pasta e a ferramenta criar_pasta existiam.
        answer = ('Desculpe, mas não consigo criar pastas diretamente. Você pode fazer isso manualmente ou me '
                  'fornecer mais detalhes sobre o que você precisa fazer com a pasta "parquinho da distopia"?')
        msg = honesty.retry_message("crie uma pasta no parquinho da distopia", answer, attempted=False, acted=False,
                                    actions=("criar_arquivo", "criar_pasta"))
        self.assertTrue(msg.startswith("[Aviso do sistema]"))
        self.assertIn("criar_pasta", msg)
        # Sem ferramenta de ação oferecida, "não consigo" é a resposta honesta.
        self.assertIsNone(honesty.retry_message("crie uma pasta Fotos", "Não consigo, senhor: esta conta não tem "
                                                "essa permissão.", attempted=False, acted=False))

    def test_announces_without_doing(self):
        for answer in ("Vou listar os compromissos de 2026-12-03 na sua agenda.", "Certo, vou verificar agora.",
                       "Ok, senhor, vou consultar a pasta."):
            with self.subTest(answer=answer):
                self.assertTrue(honesty.announces_without_doing(answer))
        for answer in ("Vou listar: Python, Java e C.\n" + "x" * 250,  # já é uma resposta longa
                       "Quer que eu vou listar?",  # pergunta de volta
                       "Python, Java e C.", "", "A pasta tem 3 arquivos. Vou listar outros se quiser"):
            with self.subTest(answer=answer):
                self.assertFalse(honesty.announces_without_doing(answer))

    def test_coherent_answers_pass(self):
        cases = [
            # ação feita de verdade
            ("crie a pasta Fotos", "Pasta Fotos criada.", True, True),
            # recusa relatada corretamente
            ("crie o arquivo x.txt com oi", "O arquivo não foi criado: o senhor recusou.", True, False),
            # pede o que falta
            ("crie um arquivo", "Qual nome o senhor quer para o arquivo?", False, False),
            # pedido de código, não de ação no PC
            ("Crie uma função em Python que soma dois números.", "```python\ndef soma(a, b):\n    return a + b\n```\nVocê pode usar assim.", False, False),
            # pergunta comum que fala de algo "criado"
            ("Quando o Python foi criado?", "O Python foi criado em 1991.", False, False),
            # leitura
            ("O que tem na cena?", "A cena tem um cubo, uma câmera e uma luz.", False, False),
        ]
        for request, answer, attempted, acted in cases:
            with self.subTest(request=request):
                self.assertIsNone(honesty.retry_message(request, answer, attempted=attempted, acted=acted))


def _chunk(content="", tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return json.dumps({"message": message, "done": False}) + "\n" + json.dumps({"done": True, "done_reason": "stop"}) + "\n"


class AgentRetryTest(unittest.TestCase):
    def run_agent(self, answers, request):
        sent = []

        def fake_ollama(req: httpx.Request) -> httpx.Response:
            sent.append(json.loads(req.content))
            return httpx.Response(200, text=answers[min(len(sent), len(answers)) - 1])

        async def go():
            events = []
            transport = httpx.MockTransport(fake_ollama)
            async with httpx.AsyncClient(transport=transport) as client:
                async for event in agent.run(client, [{"role": "user", "content": request}], ADMIN_CTX):
                    events.append(event)
            return events

        return asyncio.run(go()), sent

    def test_false_claim_is_retracted_and_answered_again(self):
        events, sent = self.run_agent(
            [_chunk("Material vermelho aplicado com sucesso."), _chunk("Não tenho ferramenta para isso, senhor.")],
            "Aplique um material vermelho no Cube.",
        )
        kinds = [e["type"] for e in events]
        self.assertEqual(kinds, ["token", "retract", "token", "done"])
        self.assertEqual(len(sent), 2)
        self.assertIn("[Aviso do sistema]", sent[1]["messages"][-1]["content"])

    def test_retries_only_once(self):
        claim = _chunk("Material vermelho aplicado com sucesso.")
        events, sent = self.run_agent([claim, claim, claim], "Aplique um material vermelho no Cube.")
        self.assertEqual([e["type"] for e in events].count("retract"), 1)
        self.assertEqual(len(sent), 2)

    def test_call_written_as_name_and_json_is_executed(self):
        events, sent = self.run_agent(
            [_chunk('ler_arquivo {"caminho": "Z:\\\\nao-existe.txt"}'), _chunk("O arquivo não existe, senhor.")],
            "leia o arquivo Z:\\nao-existe.txt",
        )
        kinds = [e["type"] for e in events]
        self.assertEqual(kinds[:3], ["token", "retract", "tool_call"])
        self.assertEqual(events[2]["name"], "ler_arquivo")
        self.assertEqual(len(sent), 2)

    def test_announcement_without_call_is_answered_again(self):
        # Caso real (agenda): "Vou listar os compromissos…" e parou, sem chamar nada.
        events, sent = self.run_agent(
            [_chunk("Vou listar os compromissos de 2026-12-03 na sua agenda."), _chunk("Não tenho agenda, senhor.")],
            "Quais compromissos eu tenho em 2026-12-03?",
        )
        self.assertEqual([e["type"] for e in events], ["token", "retract", "token", "done"])
        self.assertEqual(len(sent), 2)
        self.assertEqual(sent[1]["messages"][-1]["content"], honesty.RETRY_ANNOUNCED)

    def test_unasked_listing_is_dropped(self):
        # Casos reais: "Liste 3 linguagens" virava listar_diretorio(".") e, depois, "<pasta>\linguagens".
        for path in (".", r"C:\pastas\Projeto\linguagens"):
            with self.subTest(path=path):
                call = [{"function": {"name": "listar_diretorio", "arguments": {"caminho": path}}}]
                events, sent = self.run_agent([_chunk(tool_calls=call), _chunk("Python, Java e C.")],
                                              "Liste 3 linguagens de programação.")
                self.assertEqual([e["type"] for e in events], ["token", "done"])  # nenhuma tool_call na tela
                self.assertEqual(len(sent), 2)
                self.assertEqual(sent[1]["messages"][-1]["content"], agent.UNASKED_LISTING_NOTE)

    def test_asked_listing_still_runs(self):
        call = [{"function": {"name": "listar_diretorio", "arguments": {"caminho": "."}}}]
        events, _ = self.run_agent([_chunk(tool_calls=call), _chunk("Aqui estão, senhor.")],
                                   "liste as pastas que você pode ver")
        self.assertIn("tool_call", [e["type"] for e in events])

    def test_normal_answer_is_untouched(self):
        events, sent = self.run_agent([_chunk("Canberra.")], "Qual a capital da Austrália?")
        self.assertEqual([e["type"] for e in events], ["token", "done"])
        self.assertEqual(len(sent), 1)


if __name__ == "__main__":
    unittest.main()

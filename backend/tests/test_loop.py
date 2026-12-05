import asyncio
import json
import unittest

import httpx

from app import agent, modes
from app.tools.context import ToolContext

INTRO = "Entendido, senhor. Vamos aprofundar mais em como organizar suas finanças.\n\n"
SECTION = (
    "{n}. Use um aplicativo de gerenciamento financeiro\n"
    "Passo 1: Escolha um aplicativo de gerenciamento financeiro\n"
    "Existem várias ferramentas disponíveis para ajudar na gestão financeira, tanto online quanto offline.\n"
    "* Google Sheets: Excelente para planilhas simples e colaborativas.\n"
    "* Microsoft Excel: Para usuários mais avançados que preferem um ambiente familiar.\n"
    "Passo 2: Importe seus dados\n"
    "Importe seus dados de registro de receitas e despesas para o aplicativo de gerenciamento financeiro.\n"
    "Passo 3: Crie um orçamento\n"
    "Use o aplicativo para criar um orçamento. Defina metas mensais e anuais, e organize suas despesas.\n\n"
)


def looping_answer(sections=6):
    # Caso real: a partir da seção 6, a mesma seção volta com outro número até o teto de tokens.
    return INTRO + "".join(SECTION.format(n=n) for n in range(6, 6 + sections))


class RepetitionStartTest(unittest.TestCase):
    def test_cuts_at_the_first_repeated_section(self):
        # Como no streaming: o texto cresce e a checagem roda a cada pedaço.
        text = looping_answer()
        for end in range(1, len(text) + 1):
            if (cut := agent._repetition_start(text[:end])) is not None:
                break
        else:
            self.fail("repetição não detectada")
        # Corta no início da linha da primeira cópia: o "7." da seção repetida sai junto.
        self.assertEqual(text[:cut].rstrip(), (INTRO + SECTION.format(n=6)).rstrip())
        self.assertLess(end, len(INTRO) + 2 * len(SECTION) + 10)

    def test_numbered_short_sections_cycling(self):
        # Segundo caso real: 4 seções curtas em rodízio, só a numeração muda ("23." / "27.").
        cycle = [
            "Crie um Plano de Contingência\nTenha um plano de contingência para lidar com despesas imprevistas.",
            "Aprenda sobre Economia de Tempo\nAprenda sobre economia de tempo e economize tempo em tarefas repetitivas.",
            "Crie um Plano de Aposentadoria\nComece a pensar em aposentadoria e outros eventos futuros.",
            "Aprenda sobre Economia de Saúde\nAprenda sobre economia de saúde e economize em contas de saúde.",
        ]
        head = "".join(f"{n}. Item próprio {n}\nTexto que não se repete, número {n * 7919}.\n\n" for n in range(1, 19))
        text = head + "".join(f"{n}. {cycle[(n - 19) % 4]}\n\n" for n in range(19, 150))
        for end in range(1, len(text) + 1):
            if (cut := agent._repetition_start(text[:end])) is not None:
                break
        else:
            self.fail("repetição numerada não detectada")
        kept = text[:cut].rstrip()
        self.assertTrue(kept.endswith("contas de saúde."))
        # Fica o primeiro rodízio completo (19 a 22); a cópia que começa no 23 sai.
        self.assertIn("22. Aprenda sobre Economia de Saúde", kept)
        self.assertNotIn("\n23. ", kept)

    def test_normal_answers_are_left_alone(self):
        varied = "".join(f"{n}. Item {n}: explicação própria número {n * 7919} sobre o tema.\n" for n in range(200))
        for text in ("Canberra.", varied, INTRO + SECTION.format(n=1)):
            with self.subTest(text=text[:30]):
                self.assertIsNone(agent._repetition_start(text))


def _stream(text, piece=40):
    lines = [json.dumps({"message": {"role": "assistant", "content": text[i : i + piece]}, "done": False})
             for i in range(0, len(text), piece)]
    lines.append(json.dumps({"done": True, "done_reason": "length"}))
    return "\n".join(lines) + "\n"


class AgentLoopTest(unittest.TestCase):
    def run_agent(self, body):
        calls = []

        def fake_ollama(req: httpx.Request) -> httpx.Response:
            calls.append(req)
            return httpx.Response(200, text=body)

        async def go():
            events = []
            async with httpx.AsyncClient(transport=httpx.MockTransport(fake_ollama)) as client:
                async for event in agent.run(client, [{"role": "user", "content": "vamos nos aprofundar mais"}],
                                             ToolContext(), modes.resolve("low", "conversa")):
                    events.append(event)
            return events

        return asyncio.run(go()), calls

    def test_loop_is_stopped_and_trimmed(self):
        events, calls = self.run_agent(_stream(looping_answer(sections=20)))
        kinds = [e["type"] for e in events]
        self.assertEqual(kinds[-4:], ["retract", "token", "note", "done"])
        self.assertNotIn("truncated", kinds)
        final = events[-3]["text"]
        self.assertEqual(final.strip(), (INTRO + SECTION.format(n=6)).strip())
        self.assertEqual(events[-2]["text"], agent.LOOP_NOTE)
        self.assertEqual(len(calls), 1)

    def test_answer_without_loop_is_untouched(self):
        text = INTRO + SECTION.format(n=1)
        events, _ = self.run_agent(_stream(text))
        kinds = [e["type"] for e in events]
        self.assertNotIn("retract", kinds)
        self.assertNotIn("note", kinds)
        self.assertEqual("".join(e["text"] for e in events if e["type"] == "token"), text)


class HistorianDirectiveTest(unittest.TestCase):
    def test_token_budget_is_a_ceiling_not_a_goal(self):
        directive = modes.resolve("high", "historiador", 8192).directive
        self.assertNotIn("aproveitando", directive)
        self.assertIn("não é meta", directive)


if __name__ == "__main__":
    unittest.main()

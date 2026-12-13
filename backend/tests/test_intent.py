import unittest
from pathlib import Path

from app.agent import _forced_call
from app.tools.context import ToolContext
from app.tools.intent import document_call, followup_document_call, listing_call, mentions_files

ROOTS = (Path(r"F:\Projeto Distopic"), Path("F:\\"), Path(r"C:\Users\Guilh\OneDrive\Desktop"))


def target(text):
    call = listing_call(text, ROOTS)
    return call and call["function"]["arguments"]["caminho"]


class ListingIntentTest(unittest.TestCase):
    def test_obvious_listing_requests(self):
        cases = {
            "consegue listar algumas pastas do desktop?": r"C:\Users\Guilh\OneDrive\Desktop",
            "e do F:\?": "F:\\",
            "consegue listar algumas pastas do F:\?": "F:\\",
            "O que tem na minha área de trabalho?": r"C:\Users\Guilh\OneDrive\Desktop",
            "mostre o conteúdo de F:\Parquinho da Distopia": r"F:\Parquinho da Distopia",
            "liste a pasta Projeto Distopic": r"F:\Projeto Distopic",
            "e do f:": "f:\\",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(target(text), expected)

    def test_everything_else_stays_with_the_model(self):
        for text in (
            "Qual a diferença entre lista e tupla em python?",
            "liste os planetas do sistema solar",
            "crie a pasta teste no desktop",
            "apague os arquivos do F:\temp",
            r"leia o arquivo F:\Projeto Distopic\README.md",
            "onde está a pasta backend?",
            "o que é um desktop?",
            "bom dia",
            # "e o" no meio da frase não é "e do desktop?" (caso real: listava a pasta Projeto).
            "Qual é o nome do meu projeto distopic e o prazo de entrega?",
        ):
            with self.subTest(text=text):
                self.assertIsNone(listing_call(text, ROOTS))


class MentionsFilesTest(unittest.TestCase):
    def test_requests_about_the_computer(self):
        for text in ("liste as pastas", "o que tem aqui?", "e dentro dela?", "mostra os arquivos do projeto",
                     "o que tem na área de trabalho?", r"liste F:\Jogos", "liste a pasta Projeto Distopic"):
            with self.subTest(text=text):
                self.assertTrue(mentions_files(text, ROOTS))

    def test_other_lists(self):
        for text in ("Liste 3 linguagens de programação.", "liste os planetas do sistema solar",
                     "me mostra um exemplo de recursão", "Quais compromissos eu tenho amanhã?"):
            with self.subTest(text=text):
                self.assertFalse(mentions_files(text, ROOTS))


DOCS = ("manual-robo.md", "Contrato_Aluguel_2025.pdf")


class DocumentIntentTest(unittest.TestCase):
    def test_questions_about_sent_documents(self):
        for text in (
            "Segundo o manual do robô, quanto tempo a bateria leva para carregar?",
            "qual o valor do aluguel?",
            "o que diz o pdf sobre multa?",
            "No documento, qual é o prazo?",
        ):
            with self.subTest(text=text):
                call = document_call(text, DOCS)
                self.assertEqual(call["function"]["name"], "buscar_documentos")
                self.assertEqual(call["function"]["arguments"]["consulta"], text)

    def test_other_requests_are_left_to_the_model(self):
        for text in ("Qual a capital da França?", "bom dia", "crie o arquivo manual.txt", "apague o contrato"):
            with self.subTest(text=text):
                self.assertIsNone(document_call(text, DOCS))

    def test_no_documents_no_search(self):
        self.assertIsNone(document_call("Segundo o manual, quanto tempo?", ()))


class FollowupDocumentTest(unittest.TestCase):
    PREVIOUS = "o que voce leu do pdf que enviei?"

    def history(self, follow_up, searched=True):
        turn = [{"role": "user", "content": self.PREVIOUS}]
        if searched:
            turn += [
                {"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": "buscar_documentos", "arguments": {"consulta": self.PREVIOUS}}}]},
                {"role": "tool", "tool_name": "buscar_documentos", "content": "trechos"},
            ]
        return turn + [{"role": "assistant", "content": "O documento fala de..."}, {"role": "user", "content": follow_up}]

    def forced(self, messages):
        schemas = [{"function": {"name": "buscar_documentos"}}]
        return _forced_call(messages, schemas, ToolContext(user_id="u", document_names=("espec.pdf",)))

    def test_follow_up_after_a_search_searches_again(self):
        # Caso real: "consegue detalhar ainda mais?" foi respondido sem buscar, com detalhes inventados.
        for text in ("consegue detalhar ainda mais?", "explica melhor", "e sobre a autenticação?"):
            with self.subTest(text=text):
                call = self.forced(self.history(text))
                self.assertEqual(call[0]["function"]["name"], "buscar_documentos")
                self.assertIn(self.PREVIOUS, call[0]["function"]["arguments"]["consulta"])
                self.assertIn(text, call[0]["function"]["arguments"]["consulta"])

    def test_no_previous_search_or_other_request(self):
        self.assertIsNone(self.forced(self.history("consegue detalhar ainda mais?", searched=False)))
        self.assertIsNone(self.forced(self.history("qual a capital da França?")))
        self.assertIsNone(followup_document_call("detalhe mais", None))
        self.assertIsNone(followup_document_call("crie um resumo em resumo.txt", "pergunta"))


if __name__ == "__main__":
    unittest.main()

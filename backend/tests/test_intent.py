import unittest
from pathlib import Path

from app.tools.intent import document_call, listing_call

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
        ):
            with self.subTest(text=text):
                self.assertIsNone(listing_call(text, ROOTS))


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


if __name__ == "__main__":
    unittest.main()

import unittest
from pathlib import Path

from app.tools.intent import listing_call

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


if __name__ == "__main__":
    unittest.main()

"""Pedidos de listagem óbvios ("liste o F:\\", "e do desktop?") viram uma chamada de listar_diretorio
feita pelo backend, antes do modelo.

Motivo: o qwen2.5-coder:7b decide mal quando chamar ferramenta no meio de uma conversa. No 2º
turno ele reaproveita a lista anterior, inventa pastas ou diz que não tem permissão (medido:
1 acerto em 10). Aqui só entram pedidos inequívocos: intenção de listar + um alvo identificável
(caminho absoluto ou o nome de uma pasta liberada). O resto continua com o modelo, e a chamada
passa pelas mesmas validações de qualquer outra (tools.prepare / sandbox).
"""
from __future__ import annotations

import re
from pathlib import Path

from ..config import settings
from .procurar import _norm

# "Área de Trabalho" é como o Windows em português chama o Desktop.
_SYNONYMS = {"area de trabalho": "desktop"}
_LIST = re.compile(
    r"\b(list\w*|mostr\w*|exib\w*|o que (tem|ha|existe)|conteudo|quais (sao )?(as )?(pastas|arquivos)|"
    r"(pastas|arquivos) (do|da|de|no|na)|e (do|da|no|na|o|a))\b"
)
_OTHER_ACTION = re.compile(r"\b(cri\w*|apag\w*|delet\w*|remov\w*|mov\w*|renome\w*|salv\w*|escrev\w*|edit\w*|abr\w*|le(ia|r)?)\b")
_PATH = re.compile(r"(?<![\w])([a-z]:(?:\\[^\n\"'?*<>|]*)?)(?![\w])", re.IGNORECASE)


def _target(text: str, roots: tuple[Path, ...]) -> str | None:
    if m := _PATH.search(text):
        path = m.group(1).rstrip(" .,;!")
        return path + "\\" if path.endswith(":") else path  # "F:" sozinho = raiz do disco
    norm = _norm(text)
    for alias, name in _SYNONYMS.items():
        norm = norm.replace(alias, name)
    haystack = " " + re.sub(r"[^\w\- ]", " ", norm) + " "
    for root in roots:
        name = _norm(root.name)  # a raiz de um disco (F:\) não tem nome: só por caminho
        if name and f" {name} " in haystack:
            return str(root)
    return None


# Pergunta que cita um documento enviado ("segundo o manual…", "no pdf que mandei…").
_DOC_REF = re.compile(
    r"\b(segundo|conforme|de acordo com|no|na|do|da|pelo|pela|nos|nas|diz|dizem|fala)\s+(o |a |os |as |meu |minha )?"
    r"(manual|documento|documentos|doc|pdf|apostila|contrato|relatorio|arquivo que (enviei|mandei))\b"
)
# Pedidos de mexer em algo não são perguntas sobre documentos.
_CHANGE = re.compile(r"\b(cri\w*|apag\w*|delet\w*|exclu\w*|remov\w*|mov\w*|renome\w*|salv\w*|escrev\w*)\b")
_GENERIC_DOC_WORDS = {"documento", "arquivo", "teste", "final", "novo", "nova", "versao", "copia", "anexo", "scan"}


def _doc_words(name: str) -> set[str]:
    stem = _norm(Path(name).stem)
    return {w for w in re.split(r"[^\w]+|_", stem) if len(w) >= 4 and not w.isdigit() and w not in _GENERIC_DOC_WORDS}


def document_call(text: str, names: tuple[str, ...]) -> dict | None:
    """buscar_documentos feita pelo backend quando a pergunta cita um documento enviado.

    Sem isso o modelo às vezes responde "o manual não tem essa informação" sem ter aberto o manual.
    """
    norm = _norm(text)
    if not names or len(norm) > 300 or _CHANGE.search(norm):
        return None
    words = set(re.findall(r"\w+", norm))
    if not _DOC_REF.search(norm) and not any(_doc_words(name) & words for name in names):
        return None
    return {"function": {"name": "buscar_documentos", "arguments": {"consulta": text.strip()[:500]}}}


# "Consegue detalhar?", "explica melhor", "e sobre a autenticação?" logo depois de uma busca.
_FOLLOWUP = re.compile(
    r"\b(detalh\w*|aprofund\w*|expli\w*|continu\w*|exemplos?|resum\w*|mais (sobre|detalhes|informac\w*)"
    r"|fale mais|fala mais|o que mais|e sobre|cite|onde (diz|fala)|qual parte|que parte|trecho\w*)\b"
)


def followup_document_call(text: str, previous_query: str | None) -> dict | None:
    """Nova busca quando a pergunta continua a anterior, que consultou os documentos.

    Sem isso o modelo "detalha" com explicações genéricas que não estão no documento (medido).
    A consulta junta a pergunta anterior com a nova, para achar trechos do mesmo assunto.
    """
    norm = _norm(text)
    if not previous_query or len(norm) > 160 or _CHANGE.search(norm) or not _FOLLOWUP.search(norm):
        return None
    query = f"{previous_query.strip()} {text.strip()}"[:500]
    return {"function": {"name": "buscar_documentos", "arguments": {"consulta": query}}}


# Palavras que mostram que o pedido é sobre o computador (pastas, arquivos, discos).
_FILE_WORDS = re.compile(
    r"\b(pastas?|diretorios?|arquivos?|desktop|area de trabalho|disco|drive|unidade|raiz|caminho|aqui|ai|dela|dele"
    r"|nela|nele|dentro)\b"
)


def mentions_files(text: str, roots: tuple[Path, ...] | None = None) -> bool:
    """O pedido fala de pastas/arquivos (ou cita um caminho ou uma pasta liberada)?

    "Liste 3 linguagens de programação" não fala: o "liste" ali não é listar pasta (caso real: o
    modelo chamava listar_diretorio(".") toda vez).
    """
    roots = settings.allowed_roots if roots is None else roots
    return bool(_FILE_WORDS.search(_norm(text))) or _target(text, roots) is not None


def listing_call(text: str, roots: tuple[Path, ...] | None = None) -> dict | None:
    """Chamada no formato do Ollama ({"function": {...}}) ou None se o pedido não é inequívoco."""
    roots = settings.allowed_roots if roots is None else roots
    norm = _norm(text)
    if len(norm) > 200 or not _LIST.search(norm) or _OTHER_ACTION.search(norm):
        return None
    target = _target(text, roots)
    if target is None:
        return None
    return {"function": {"name": "listar_diretorio", "arguments": {"caminho": target}}}

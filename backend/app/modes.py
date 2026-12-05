"""Tipos de Esforço e Tipos de Retorno: dois controles independentes por mensagem.

- Esforço (`effort_level`): quanto a Distopia trabalha para responder — tamanho
  da janela de contexto (num_ctx), se há ferramentas (arquivos, MCP, busca nos
  documentos), quantos trechos o RAG traz e quantas idas e voltas o agente faz.
- Retorno (`response_mode`): o tamanho e o estilo do que ela escreve — o teto de
  tokens de saída (num_predict) e uma diretriz curta de formato.

A diretriz NÃO vai como mensagem de sistema: no /api/chat do Ollama uma mensagem
`system` substitui o SYSTEM do Modelfile (persona e regras das ferramentas). Ela
entra como nota no fim da última mensagem do usuário, só no pedido ao modelo —
nunca no banco nem na tela (ver agent.run).

Trocar de esforço muda o num_ctx, e o Ollama recarrega o modelo quando o num_ctx
muda (~10 s na primeira mensagem depois da troca). O esforço "alto" usa o
DISTOPIA_NUM_CTX, o mesmo do pré-aquecimento: é o comportamento de antes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .config import settings

EffortLevel = Literal["low", "medium", "high"]
ResponseMode = Literal["resumo", "conversa", "projetos", "historiador"]

DEFAULT_EFFORT: EffortLevel = "high"
DEFAULT_RESPONSE: ResponseMode = "conversa"
DEFAULT_CUSTOM_MAX_TOKENS = 1500
MIN_CUSTOM_MAX_TOKENS = 100
MAX_CUSTOM_MAX_TOKENS = 8192

CHARS_PER_TOKEN = 4  # estimativa conservadora para português
# Tokens fixos de todo pedido: o SYSTEM do Modelfile (~4 mil caracteres) e, com
# ferramentas, os esquemas delas (~3,3 mil caracteres com as seis nativas).
PROMPT_OVERHEAD_TOKENS = {False: 1400, True: 2600}
MIN_HISTORY_TOKENS = 1024  # sempre sobra espaço para a pergunta e o turno anterior


@dataclass(frozen=True)
class Effort:
    num_ctx: int
    tools: bool  # ferramentas do PC, MCP e buscar_documentos
    max_steps: int  # idas e voltas modelo <-> ferramentas por mensagem
    rag_top_k: int  # trechos dos documentos por busca
    rag_max_chars: int  # teto do texto dos trechos devolvidos ao modelo
    directive: str = ""


@dataclass(frozen=True)
class Response:
    num_predict: int
    directive: str


EFFORTS: dict[str, Effort] = {
    "low": Effort(
        num_ctx=min(4096, settings.num_ctx),
        tools=False,
        max_steps=1,
        rag_top_k=0,
        rag_max_chars=0,
        directive=(
            "Esforço baixo: nesta mensagem não há ferramentas nem busca nos documentos. "
            "Responda com o que já sabe; se o pedido depender de arquivos deste computador "
            "ou dos documentos enviados, diga em uma frase que é preciso subir o esforço."
        ),
    ),
    "medium": Effort(num_ctx=min(8192, settings.num_ctx), tools=True, max_steps=3, rag_top_k=3, rag_max_chars=2000),
    "high": Effort(num_ctx=settings.num_ctx, tools=True, max_steps=5, rag_top_k=6, rag_max_chars=4500),
}

RESPONSES: dict[str, Response] = {
    "resumo": Response(
        250, "Formato: resposta curta e objetiva, em no máximo 5 tópicos diretos ou 3 frases, sem introdução."
    ),
    # Sem nota: o estilo da persona no Modelfile já é o de conversa. Assim o modo
    # padrão manda ao modelo exatamente o que o usuário escreveu, como antes.
    "conversa": Response(settings.num_predict, ""),
    "projetos": Response(
        4096,
        "Formato: resposta completa. Entregue código inteiro, sem abreviar com \"...\" nem omitir partes, "
        "e organize arquitetura, planos e explicações em seções com títulos quando ajudar.",
    ),
    "historiador": Response(
        DEFAULT_CUSTOM_MAX_TOKENS,
        # "Aproveite o espaço" fazia o 7B encher 8 mil tokens repetindo seções: o número é teto, não meta.
        "Formato: resposta aprofundada, com contexto e detalhes. O limite é de cerca de {tokens} tokens, "
        "mas não é meta: termine quando o assunto acabar. Cada seção traz informação nova; nunca repita "
        "uma seção nem uma lista que já escreveu.",
    ),
}


@dataclass(frozen=True)
class TurnOptions:
    """Tudo o que um turno precisa saber sobre esforço e retorno, já resolvido."""

    effort_level: str
    response_mode: str
    num_ctx: int
    num_predict: int
    tools: bool
    max_steps: int
    rag_top_k: int
    rag_max_chars: int
    history_chars: int  # orçamento do histórico enviado (agent.trim_history e memory)
    directive: str  # nota de formato acrescentada à pergunta, só no pedido ao modelo


def clamp_custom_tokens(value: int | None) -> int:
    if value is None:
        return DEFAULT_CUSTOM_MAX_TOKENS
    return max(MIN_CUSTOM_MAX_TOKENS, min(MAX_CUSTOM_MAX_TOKENS, int(value)))


def resolve(
    effort_level: str | None = None, response_mode: str | None = None, custom_max_tokens: int | None = None
) -> TurnOptions:
    """Combina esforço e retorno. Valores ausentes ou desconhecidos caem no padrão.

    O teto de saída é reduzido se não couber no contexto junto com o prompt fixo
    e um mínimo de histórico; o histórico fica com o que sobra (no máximo metade
    do contexto, como antes).
    """
    effort_level = effort_level if effort_level in EFFORTS else DEFAULT_EFFORT
    response_mode = response_mode if response_mode in RESPONSES else DEFAULT_RESPONSE
    effort, response = EFFORTS[effort_level], RESPONSES[response_mode]

    wanted = clamp_custom_tokens(custom_max_tokens) if response_mode == "historiador" else response.num_predict
    overhead = PROMPT_OVERHEAD_TOKENS[effort.tools]
    num_predict = max(MIN_CUSTOM_MAX_TOKENS, min(wanted, effort.num_ctx - overhead - MIN_HISTORY_TOKENS))
    history_tokens = max(MIN_HISTORY_TOKENS, min(effort.num_ctx // 2, effort.num_ctx - overhead - num_predict))

    notes = [effort.directive, response.directive.format(tokens=num_predict)]
    return TurnOptions(
        effort_level=effort_level,
        response_mode=response_mode,
        num_ctx=effort.num_ctx,
        num_predict=num_predict,
        tools=effort.tools,
        max_steps=effort.max_steps,
        rag_top_k=effort.rag_top_k,
        rag_max_chars=effort.rag_max_chars,
        history_chars=history_tokens * CHARS_PER_TOKEN,
        directive=" ".join(note for note in notes if note),
    )


def with_directive(content: str, directive: str) -> str:
    """A pergunta do usuário com a nota de formato no fim (só para o modelo)."""
    return f"{content}\n\n[{directive}]" if directive else content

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
# "e do desktop?" só abrindo a mensagem (pergunta de continuação): no meio da frase, "o nome do meu
# projeto e o prazo" virava listar a pasta Projeto (caso real dos evals de memória).
_LIST = re.compile(
    r"\b(list\w*|mostr\w*|exib\w*|o que (tem|ha|existe)|conteudo|quais (sao )?(as )?(pastas|arquivos)|"
    r"(pastas|arquivos) (do|da|de|no|na))\b|^\s*e (do|da|no|na|o|a)\b"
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


# Memória permanente. Guardar: o pedido tem de COMEÇAR pelo comando ("lembre que…"), depois de no
# máximo uma saudação curta ("tudo certo, pode…"), para não confundir com "você lembra quando…".
# Apagar: o comando no começo ("esqueça que…") ou "tirar/apagar … da memória" em qualquer ponto.
_MEM = r"mem[oó]ria"
_PREFACE = r"^\s*(?:[^,.!?:\n]{1,30}[,.!]\s+)?(?:por\s+favor\s*,?\s*)?(?:(?:voc[eê]\s+)?(?:pode|poderia)\s+)?"
_REMEMBER = re.compile(
    _PREFACE + r"(?:lembr(?:e|ar)(?:-se)?\s+(?:de\s+)?que|guard(?:e|ar)|anot(?:e|ar)|memoriz(?:e|ar)"
    r"|salv(?:e|ar)\s+(?:isto\s+|isso\s+)?(?:na|em)\s+(?:sua\s+)?" + _MEM
    + r"|grav(?:e|ar)\s+(?:isto\s+|isso\s+)?(?:na|em)\s+(?:sua\s+)?" + _MEM + r")"
    r"(?:\s+(?:isto|isso|esta\s+informa[cç][aã]o|essa\s+informa[cç][aã]o))?"
    r"(?:\s+(?:na|em)\s+(?:sua\s+)?" + _MEM + r")?"
    r"(?:\s+(?:para|pra)\s+(?:depois|mim|sempre))?(?:\s+que)?\s*[:,\-–]?\s*(?P<fato>.+)",
    re.IGNORECASE | re.DOTALL,
)
# Comando no FIM: "amanhã preciso ir pro leo, anote isso" (caso real: guardou "isso").
_REMEMBER_END = re.compile(
    # Sem pontuação antes do comando, só vale com objeto ("… guarde isso"): "comprei um caderno pra
    # anotar" não é pedido.
    r"^\s*(?P<fato>.+?)(?P<sep>[\s,.;:!\-–]+)(?:por\s+favor\s*,?\s*)?(?:(?:voc[eê]\s+)?(?:pode|poderia)\s+)?"
    r"(?:anot|guard|memoriz|lembr|salv|grav)\w*(?P<obj>-(?:se|o|a))?"
    r"(?P<obj2>\s+(?:isso|isto|disso|disto|a[ií]|essa\s+informa[cç][aã]o|esta\s+informa[cç][aã]o))?"
    r"(?:\s+(?:na|em)\s+(?:sua\s+)?" + _MEM + r")?(?:\s+(?:para|pra)\s+(?:depois|mim|sempre))?"
    r"(?:\s*,?\s*por\s+favor)?[\s.!]*$",
    re.IGNORECASE | re.DOTALL,
)
# "isso" sozinho não é um fato: é o que veio antes do comando.
_VAGUE_FACT = re.compile(
    r"^(?:isso|isto|disso|disto|a[ií]|tudo|essa\s+informa[cç][aã]o|esta\s+informa[cç][aã]o)?"
    r"(?:\s*(?:na|em)\s+(?:sua\s+)?mem[oó]ria)?(?:\s+(?:para|pra)\s+(?:depois|mim|sempre))?[\s.!]*$",
    re.IGNORECASE,
)
_FORGET_START = re.compile(
    # "esqueça isso" sozinho é "deixa pra lá": precisa dizer o quê ("que…", "sobre…", "o pagamento…").
    _PREFACE + r"esque[cç](?:a|er)\s+(?:(?:que|o\s+que\s+eu\s+(?:disse|falei)\s+sobre|sobre|de\s+que)\s*[:,\-–]?\s*)?"
    r"(?P<fato>(?!(?:isso|isto|aquilo|tudo|a[ií]|deixa|esse\s+assunto|essa\s+parte)\b[\s,.!?]*(?:$|[,.!?;]))\S.*)",
    re.IGNORECASE | re.DOTALL,
)
# Pedido de apagar sem citar a memória ("pode remover o pagamento do leonardo"): só vale se o objeto
# bate com um fato guardado (ver memory_call).
_DELETE_ANY = re.compile(r"\b(?:remov|tir|apag|exclu|delet|esque[cç])\w*\s+(?P<obj>.+)", re.IGNORECASE | re.DOTALL)
# "pode tirar os compromissos da memória", "apague da memória a porta do servidor"
_FORGET_ANY = re.compile(
    r"\b(?:tir|remov|apag|exclu|delet)\w*\s+(?P<a>.*?)\s*da\s+(?:sua\s+)?" + _MEM
    + r"\b\s*[:,\-–]?\s*(?P<b>.*)",
    re.IGNORECASE | re.DOTALL,
)
_QUESTION = re.compile(r"^\s*(?:como|o\s+que|por\s*que|qual|quais|quando|onde)\b", re.IGNORECASE)
_MEMORY_MAX_REQUEST = 400
# Perguntas sobre o que está guardado: o backend lê a memória antes de o modelo responder.
_MEMORY_READ = re.compile(
    r"\b(o que (mais )?(eu )?(tenho (pra|para|a|que)|preciso|devo) fazer"
    r"|(quais|o que) (sao |e )?(os |as )?meus (compromissos|afazeres|lembretes|pendencias|planos)"
    r"|(quais|o que) (sao |e )?(as |os )?minhas (tarefas|pendencias|obrigacoes)"
    r"|o que (voce )?(sabe|lembra|guardou) (sobre|de) mim"
    r"|o que (tem|ha|esta|ficou)( guardado)? n(a|essa) (sua |minha )?memoria"
    r"|(verifi\w+|ve[jr]a?|consult\w+|olh\w+|cheq\w+|mostr\w+|list\w+|le[ir]a?) (a |na |minha |sua |a sua |a minha )+memoria)\b"
    r"(?! (ram|virtual|de video|do (pc|computador|celular)))"  # memória do hardware é outra coisa
)


_CLOCK = re.compile(
    r"\b(que horas? (sao|e|eh)|qual (e )?a hora|hora (atual|agora|certa)|horario atual"
    r"|que dia (e|eh) hoje|qual (e )?a data( de hoje)?|que data (e|eh) hoje|data de hoje|hoje (e|eh) que dia"
    r"|(que|qual) dia da semana (e|eh) hoje|em que (dia|ano|mes) (estamos|a gente esta))\b"
)


def clock_call(text: str) -> dict | None:
    """relogio pelo backend em "que horas são?" / "que dia é hoje?" (o modelo chutava datas do treino)."""
    norm = _norm(text)
    if len(norm) > 120 or not _CLOCK.search(norm):
        return None
    return {"function": {"name": "relogio", "arguments": {}}}


def memory_read_call(text: str) -> dict | None:
    """consultar_memoria pelo backend em "o que tenho pra fazer?", "o que você sabe sobre mim?"…"""
    norm = _norm(text)
    if len(norm) > 200 or not _MEMORY_READ.search(norm):
        return None
    return {"function": {"name": "consultar_memoria", "arguments": {}}}


def _clean_fact(text: str) -> str:
    return text.strip().rstrip(".!").strip()


def memory_call(text: str, memories: tuple[str, ...] = ()) -> dict | None:
    """lembrar/esquecer feitos pelo backend quando o pedido é inequívoco.

    O fato é o texto do usuário depois do comando, sem reescrita do modelo. No esquecer ele pode ser
    vago ("os compromissos"): a ferramenta procura o fato parecido ou devolve a lista para perguntar.
    `memories` (os fatos guardados) reconhece "remova o pagamento do leonardo" sem a palavra memória.
    """
    from .memoria import best_matches  # import tardio: memoria importa storage

    if len(text) > _MEMORY_MAX_REQUEST:
        return None
    fato = None
    if m := _FORGET_START.match(text):
        fato = _clean_fact(m.group("fato"))
    elif not _QUESTION.match(text):
        if m := _FORGET_ANY.search(text):
            fato = _clean_fact(f"{m.group('a')} {m.group('b')}")
        elif memories and not mentions_files(text) and (m := _DELETE_ANY.search(text)):
            obj = _clean_fact(m.group("obj"))
            if best_matches(obj, [{"content": c} for c in memories]):
                fato = obj
    if fato is not None:
        return {"function": {"name": "esquecer", "arguments": {"fato": fato or "tudo"}}}
    for pattern in (_REMEMBER, _REMEMBER_END):
        if m := pattern.match(text):
            if pattern is _REMEMBER_END and not (
                m.group("sep").strip() or m.group("obj") or m.group("obj2")
            ):
                continue
            fato = _clean_fact(m.group("fato")).rstrip(",;:").strip()
            if len(fato) >= 2 and not _VAGUE_FACT.match(fato) and not _QUESTION.match(fato):
                return {"function": {"name": "lembrar", "arguments": {"fato": fato}}}
    return None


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

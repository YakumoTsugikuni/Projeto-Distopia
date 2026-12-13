"""Travas de honestidade sobre ações: o modelo não pode dizer que fez o que não fez.

O qwen2.5-coder:7b, às vezes, (1) responde "Material vermelho aplicado" sem ter chamado
ferramenta nenhuma, (2) diz que criou algo que o usuário recusou, ou (3) recebe uma ordem
("mova o cubo") e ensina a fazer à mão em vez de executar. Regra no prompt não basta: aqui o
backend confere a resposta final contra o que de fato aconteceu no turno e, se não bate, pede
UMA nova resposta ao modelo (o texto errado é retirado da tela e não é gravado).

Só vale para pedidos de ação ou turnos em que uma ação foi tentada: perguntas comuns não passam
por aqui. As ações continuam pedindo a autorização do usuário como sempre.
"""
from __future__ import annotations

import re
import unicodedata

# Verbo de ação no começo do pedido ("crie…", "por favor, mova…", "pode apagar…"), mesmo depois
# de uma confirmação curta ("certo, agora crie…", "ok, então crie…" — caso real que passava batido).
_ORDER = re.compile(
    r"^\W*((certo|ok|okay|beleza|blz|entao|agora|isso|sim|perfeito|show|bom|ta|otimo|legal|pronto|e|so)\W+){0,4}"
    r"(por favor\W+)?((voce )?(pode|poderia|consegue)\s+)?"
    r"(mov[ae]r?|renome(ie|ia|ar)|apag(ue|a|ar)|exclu(a|i|ir)|delet(e|a|ar)|apli(que|ca|car)|cri(e|a|ar)"
    r"|adicion(e|a|ar)|coloqu?(e|a|ar)|salv(e|a|ar)|gir(e|a|ar)|duplique|duplicar|alter(e|a|ar)|mud(e|a|ar)"
    r"|troqu?(e|a|ar)|agend(e|a|ar)|marqu?(e|a|ar)|remov(a|e|er)|escal(e|a|ar)|redimension\w+|pint(e|a|ar)"
    r"|mont(e|a|ar))\b"
)
# Pedidos de código para o usuário copiar não são ordens para executar no PC.
_CODE_REQUEST = re.compile(r"\b(funcao|classe|codigo|script|programa|exemplo|algoritmo|regex|query|sql|metodo)\b")

_CLAIM = re.compile(
    r"\b(criei|apliquei|renomeei|movi|apaguei|exclui|adicionei|salvei|gravei|alterei|agendei|coloquei"
    r"|executei|removi|mudei|troquei|girei|pintei|duplique"
    r"|(criad|aplicad|renomead|movid|apagad|excluid|adicionad|agendad|salv|gravad|alterad|removid"
    r"|colocad|mudad|trocad|girad|pintad|duplicad)(o|a|os|as)"
    r"|com sucesso)\b",
)
_NEGATION = re.compile(r"\b(nao|recus\w*|negou|negad\w*|cancel\w*|sem autoriza\w*|falh\w*|erro)\b")
# "Explicou em vez de fazer": instruções para o usuário executar à mão.
_HOW_TO = re.compile(
    r"\b(manualmente|para executar (este|esse|o) (script|codigo)|execute (este|esse|o) (script|codigo)"
    r"|cole (este|esse|o) codigo|voce (precisa|precisara|pode) (ajustar|selecionar|abrir|ir|usar|mover|aplicar|criar))\b"
)

RETRY_DONE = (
    "[Aviso do sistema] A ação NÃO foi concluída: o usuário recusou ou a ferramenta deu erro. Responda em uma "
    "frase dizendo isso, sem afirmar que fez."
)
RETRY_NOT_CALLED = (
    "[Aviso do sistema] Você afirmou ter feito algo, mas nenhuma ferramenta foi executada neste turno. Se o "
    "usuário pediu essa ação, chame agora a ferramenta que a executa (a interface pede a autorização dele). "
    "Se nenhuma ferramenta oferecida faz isso, diga em uma frase que não consegue."
)
RETRY_HOW_TO = (
    "[Aviso do sistema] O usuário pediu para FAZER, não para explicar como fazer. Chame agora a ferramenta "
    "que executa isso (a interface pede a autorização dele). Se nenhuma ferramenta oferecida faz isso, diga "
    "em uma frase que não consegue."
)
# Resposta fixa (sem chamar o modelo de novo) quando, no esforço baixo, ele ensina a fazer à mão.
LOW_EFFORT_ANSWER = (
    "Com o esforço Baixo fico sem ferramentas, senhor: não mexo em arquivos nem pastas. "
    "Suba o esforço para Médio ou Alto e peça de novo."
)

RETRY_TREE = (
    "[Aviso do sistema] O usuário pediu para CRIAR a estrutura, e você só a desenhou no texto. Chame agora "
    "criar_estrutura com a pasta raiz e todos os caminhos, numa chamada só (a interface pede a autorização "
    "dele). Se não souber em que pasta criar, pergunte só isso, em uma frase."
)

# Árvore de pastas desenhada no texto ("├── src/", "└── app.js").
_TREE = re.compile(r"(├──|└──|\|--|`--)\s*\S")

RETRY_REFUSED = (
    "[Aviso do sistema] Você disse que não consegue, mas há ferramentas de ação oferecidas a você neste turno: "
    "{actions}. Se uma delas faz o que o usuário pediu, chame-a agora (a interface pede a autorização dele). "
    "Se faltar um dado que só ele sabe (por exemplo, o nome), pergunte só isso, em uma frase. Só diga que não "
    "consegue se nenhuma dessas ferramentas fizer o pedido."
)
# "Não consigo criar pastas", "não posso fazer isso diretamente": recusa de algo que talvez ela possa.
_REFUSAL = re.compile(
    r"\b(nao (consigo|posso|sou capaz|tenho (como|acesso|permissao))|nao e possivel|sou incapaz"
    r"|nao tenho a capacidade)\b"
)


RETRY_ANNOUNCED = (
    "[Aviso do sistema] Você disse que ia fazer isso, mas não chamou nenhuma ferramenta. Chame agora a "
    "ferramenta que faz o que você anunciou. Se nenhuma ferramenta oferecida faz isso, diga em uma frase que "
    "não consegue."
)
# "Vou listar os compromissos de 2026-12-03 na sua agenda." e mais nada (caso real): anunciou e parou.
_ANNOUNCE = re.compile(
    r"^\W*((ok|certo|claro|entendido|beleza|perfeito|sim)\W+)?(senhor\W+)?"
    r"(vou|irei|deixa eu|deixe-me|deixe me|vou agora|ja vou)\s+(agora\s+|ja\s+)?"
    r"(listar|verificar|consultar|buscar|procurar|ler|abrir|checar|ver|olhar|pesquisar|conferir|criar|mostrar|"
    r"executar|acessar|analisar|examinar)\b"
)
_ANNOUNCE_MAX = 200  # anúncio curto: depois disso já é uma resposta de verdade


def announces_without_doing(answer: str) -> bool:
    """A resposta só anuncia uma ação ("Vou listar…") sem trazer resultado nenhum?"""
    text = _plain(answer).strip()
    return bool(text) and len(text) <= _ANNOUNCE_MAX and not text.endswith("?") and bool(_ANNOUNCE.search(text))


# Memória permanente: só o backend grava ou apaga (tools/memoria.py). Se nenhuma dessas ferramentas
# rodou no turno e a resposta diz que mexeu (ou vai mexer) na memória, é mentira. Caso real:
# "Vou remover o compromisso … da sua memória permanente" e o item continuou lá.
_MEMORY_PLACE = re.compile(r"\b(memoria permanente|(sua|minha) memoria)\b")
# Só a ação (feita ou anunciada). Ler a memória é legítimo: "não há nada guardado na sua memória",
# "na sua memória está guardado: academia…" (caso real: a 1ª versão desta trava trocava essa resposta).
_MEMORY_VERB = r"(remov|apag|tir|exclu|delet|guard|anot|salv|adicion|registr|grav|memoriz)"
_MEMORY_CHANGE = re.compile(
    rf"\b((vou|irei|ja vou|vamos)\s+(agora\s+)?{_MEMORY_VERB}\w*"
    r"|(removi|apaguei|tirei|exclui|deletei|guardei|anotei|salvei|adicionei|registrei|gravei|memorizei)"
    r"|(?<!nao )(foi|foram|sera|serao)\s+(devidamente\s+)?(removid|apagad|tirad|excluid|deletad)[oa]s?\b"
    r"|nao sera mais lembrad)"
)
MEMORY_UNCHANGED_ANSWER = (
    "Não alterei sua memória permanente, senhor. Para guardar, diga \"lembre que…\"; para apagar, "
    "\"esqueça que…\" ou \"tire … da memória\". Também é possível apagar em Conta → Memória."
)


def claims_memory_change(answer: str) -> bool:
    """A resposta afirma ou anuncia ter guardado/apagado algo na memória permanente?"""
    text = _plain(answer)
    return bool(_MEMORY_PLACE.search(text)) and bool(_MEMORY_CHANGE.search(text))


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFD", text)
    return "".join(c for c in text if unicodedata.category(c) != "Mn").casefold()


def is_order(request: str) -> bool:
    text = _plain(request)
    return bool(_ORDER.search(text)) and not _CODE_REQUEST.search(text)


def claims_done(answer: str) -> bool:
    """Afirma ter concluído uma ação? Pergunta de volta ("…a pasta a ser criada?") não conta."""
    text = _plain(answer).strip()
    if text.endswith("?"):
        return False
    return bool(_CLAIM.search(text)) and not _NEGATION.search(text)


def retry_message(
    request: str, answer: str, *, attempted: bool, acted: bool, actions: tuple[str, ...] = ()
) -> str | None:
    """Mensagem para pedir outra resposta ao modelo, ou None se a resposta é coerente.

    attempted: alguma ferramenta de ação (escrita/execução) foi chamada neste turno.
    acted: alguma delas terminou com sucesso.
    actions: nomes das ferramentas de ação oferecidas (para a recusa falsa).
    """
    if acted:
        return None
    order = is_order(request)
    if claims_done(answer) and (attempted or order):
        return RETRY_DONE if attempted else RETRY_NOT_CALLED
    if not order or attempted:
        return None
    text = _plain(answer)
    if "criar_estrutura" in actions and len(_TREE.findall(answer)) >= 2 and not answer.rstrip().endswith("?"):
        return RETRY_TREE
    if actions and _REFUSAL.search(text):
        # Vale mesmo terminando em pergunta: "não consigo criar pastas… pode fazer à mão?" (visto de verdade).
        return RETRY_REFUSED.format(actions=", ".join(actions))
    if _HOW_TO.search(text) and not answer.rstrip().endswith("?"):
        return RETRY_HOW_TO
    return None

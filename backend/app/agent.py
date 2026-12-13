"""Laço do agente: modelo -> chamadas de ferramenta -> modelo, até a resposta final."""
from __future__ import annotations

import contextlib
import json
import re
from collections.abc import AsyncIterator

import httpx

from . import confirmations, honesty, modes, tools
from .config import settings
from .ollama_client import chat_stream
from .tools import intent, memoria
from .tools.context import ToolContext
from .tools.sandbox import ToolError, invented_name

MAX_STEPS = 5  # limite de idas e voltas modelo<->ferramentas no esforço alto (ver modes.py)
# Ferramentas que criam algo com um nome: o nome tem de vir do pedido do usuário.
CREATES_NAMED = {"criar_arquivo", "criar_pasta"}


def trim_history(messages: list[dict], budget_chars: int | None = None) -> list[dict]:
    """Mantém as mensagens mais recentes que cabem no orçamento do histórico.

    Padrão: ~metade do contexto (4 caracteres por token); a outra metade fica
    para o prompt de sistema, as ferramentas e a resposta. Com Esforço e Retorno,
    o orçamento vem de modes.resolve (`history_chars`).
    """
    budget = budget_chars if budget_chars is not None else settings.num_ctx * 2
    kept: list[dict] = []
    for message in reversed(messages):
        budget -= len(message["content"])
        if budget < 0 and kept:
            break
        kept.append(message)
    kept.reverse()
    # Não começa por uma resposta ou resultado de ferramenta solto.
    while len(kept) > 1 and kept[0]["role"] != "user":
        kept.pop(0)
    return kept


# Modelos pequenos (qwen2.5-coder em especial) às vezes escrevem a chamada de
# ferramenta como JSON no texto, em vez de usar o campo estruturado `tool_calls`.
_TOOL_TEXT_PREFIXES = ("{", "<tool_call", "```json", "```\n{")


def _looks_like_text(content: str) -> bool | None:
    """True = texto comum; False = parece chamada de ferramenta; None = cedo para dizer."""
    head = content.lstrip()
    if not head:
        return None
    if head.startswith(_TOOL_TEXT_PREFIXES):
        return False
    if any(prefix.startswith(head) for prefix in _TOOL_TEXT_PREFIXES):
        return None
    return True


class _TextStream:
    """Libera o texto do modelo linha a linha, retendo um possível bloco de chamada.

    O qwen às vezes escreve uma frase ("Vou listar…") e, em seguida, a chamada
    como JSON. Uma linha que começa como chamada (`{`, `<tool_call>`, ```json)
    fica retida até o fim da resposta; aí `finish()` decide se era chamada.
    """

    def __init__(self, parse_calls: bool = True) -> None:
        self.content = ""
        self.emitted = 0
        self.held_from: int | None = None
        self.parse_calls = parse_calls  # False: sem ferramentas no turno, tudo é texto

    def feed(self, text: str) -> str:
        """Acrescenta texto e devolve o trecho que já pode ir para a tela."""
        self.content += text
        if self.held_from is not None:
            return ""
        out = []
        while self.emitted < len(self.content):
            pending = self.content[self.emitted :]
            newline = pending.find("\n")
            line = pending if newline == -1 else pending[: newline + 1]
            at_line_start = self.emitted == 0 or self.content[self.emitted - 1] == "\n"
            if at_line_start:
                verdict = _looks_like_text(line)
                if verdict is False:
                    self.held_from = self.emitted
                    break
                if verdict is None and newline == -1:
                    break  # linha incompleta e ambígua: espera o resto
            out.append(line)
            self.emitted += len(line)
        return "".join(out)

    def finish(self) -> tuple[str, list[dict]]:
        """(texto restante para a tela, chamadas encontradas no bloco retido)."""
        if self.held_from is not None:
            tail = self.content[self.held_from :]
            calls = _parse_text_tool_calls(tail) if self.parse_calls else []
            if calls:
                self.content = self.content[: self.held_from].rstrip()
                return "", calls
            return tail, []
        rest = self.content[self.emitted :]
        self.emitted = len(self.content)
        return rest, []


def _strip_wrappers(content: str) -> str:
    return re.sub(r"</?tool_call>|```(?:json)?", "", content).strip()


def _unwrap_invented_tool(content: str) -> str | None:
    """O modelo às vezes inventa uma ferramenta (ex.: "responder") só para entregar texto.

    Nesse caso devolve o texto dos argumentos; nada é executado.
    """
    try:
        obj = json.loads(_strip_wrappers(content))
    except ValueError:
        return None
    arguments = obj.get("arguments") if isinstance(obj, dict) else None
    if not isinstance(arguments, dict) or not arguments or "name" not in obj:
        return None
    if not all(isinstance(value, str) for value in arguments.values()):
        return None
    return "\n".join(arguments.values())


def _parse_text_tool_calls(content: str) -> list[dict]:
    """Extrai chamadas escritas como JSON. Só aceita se TODO o texto for chamadas a
    ferramentas registradas.

    Reconhecer não é autorizar: a chamada segue para tools.prepare(), que recusa
    com um erro claro o que a conta não pode usar (em vez de o JSON cru ir para a tela).
    """
    text = _strip_wrappers(content)
    decoder = json.JSONDecoder()
    calls: list[dict] = []
    while text:
        try:
            obj, end = decoder.raw_decode(text)
        except ValueError:
            return []
        arguments = obj.get("arguments", obj.get("parameters")) if isinstance(obj, dict) else None
        if not isinstance(arguments, dict) or obj.get("name") not in tools.TOOLS:
            return []
        calls.append({"function": {"name": obj["name"], "arguments": arguments}})
        text = text[end:].strip()
    return calls


# Outra forma de chamada escrita como texto: `ler_arquivo {"caminho": "..."}`.
_NAMED_CALL = re.compile(r"^\s*`*(\w+)`*\s*(\{.*\})\s*`*\s*$", re.DOTALL)


def _parse_named_call(content: str) -> list[dict]:
    m = _NAMED_CALL.match(content)
    if not m or m.group(1) not in tools.TOOLS:
        return []
    try:
        arguments = json.loads(m.group(2))
    except ValueError:
        return []
    return [{"function": {"name": m.group(1), "arguments": arguments}}] if isinstance(arguments, dict) else []


_LOOP_BLOCK = 400  # caracteres idênticos repetidos que caracterizam um loop
LOOP_NOTE = "A resposta começou a se repetir e foi interrompida. Peça um ponto específico para continuar."


# Só o número de item no começo da linha ("23. ", "### 10) ", "**5.**"): números no meio do
# texto continuam contando, senão uma tabela ou lista de valores pareceria loop.
_ITEM_NUMBER = re.compile(r"(?m)^[ \t>#*]*(\d+)(?=[.)])")


def _repetition_start(text: str, block: int = _LOOP_BLOCK) -> int | None:
    """Onde começa a repetição, se o fim do texto já apareceu inteiro antes.

    O modelo 7B às vezes degenera e repete as mesmas seções até o teto de tokens.
    Devolve o início (na linha) da primeira cópia repetida, para cortar ali.
    O número do item não conta na comparação: no loop real as cópias só mudavam
    a numeração ("23. Crie um Plano…" / "27. Crie um Plano…").
    """
    plain: list[str] = []
    origin: list[int] = []  # posição no texto original de cada caractere de `plain`
    last = 0
    for match in _ITEM_NUMBER.finditer(text):
        start, end = match.span(1)
        plain.append(text[last:start])
        origin.extend(range(last, start))
        plain.append("#")
        origin.append(start)
        last = end
    plain.append(text[last:])
    origin.extend(range(last, len(text)))
    cut = _exact_repetition_start("".join(plain), block)
    return None if cut is None else origin[cut]


def _exact_repetition_start(text: str, block: int) -> int | None:
    if len(text) < 2 * block:
        return None
    tail_at = len(text) - block
    first = text.find(text[tail_at:], 0, len(text) - 1)
    if first == -1 or first >= tail_at:
        return None
    period = tail_at - first
    start = tail_at
    while start - period > 0 and text[start - 1] == text[start - 1 - period]:
        start -= 1
    # A volta pode parar no meio de uma linha que só coincide no fim ("finanças." / "despesas."):
    # essa linha é da parte boa, então o corte vai para o início da linha seguinte.
    if start == 0 or text[start - 1] == "\n":
        return start
    newline = text.find("\n", start)
    return newline + 1 if newline != -1 else start


async def _no_chunks() -> AsyncIterator[dict]:
    return
    yield  # pragma: no cover - faz desta função um gerador assíncrono vazio


def _forced_call(
    messages: list[dict], schemas: list[dict], context: ToolContext, tools_on: bool | None = None
) -> list[dict] | None:
    """Pedidos inequívocos que o backend atende sem esperar o modelo decidir (ver tools/intent.py).

    `tools_on`: o turno tem ferramentas (Tipo de Esforço). Padrão: há alguma oferecida.
    """
    if tools_on is None:
        tools_on = bool(schemas)
    if not messages or messages[-1]["role"] != "user":
        return None
    offered = {s["function"]["name"] for s in schemas}
    text = messages[-1]["content"]
    # Memória permanente: ferramentas ocultas (não vão ao modelo), valem para qualquer conta com
    # ferramentas neste turno (o esforço baixo não tem nenhuma).
    call = None
    if tools_on and context.user_id:
        saved = tuple(m if isinstance(m, str) else m[0] for m in context.memories)
        call = intent.memory_call(text, saved) or intent.memory_read_call(text) or intent.clock_call(text)
    if call is None and "listar_diretorio" in offered:
        call = intent.listing_call(text)
    if call is None and "buscar_documentos" in offered:
        call = intent.document_call(text, context.document_names) or intent.followup_document_call(
            text, _last_document_query(messages)
        )
    return [call] if call else None


UNASKED_LISTING_NOTE = (
    "[Aviso do sistema] O usuário não pediu para ver pastas nem arquivos do computador. Responda à pergunta "
    "dele diretamente, sem ferramentas."
)


def _drop_unasked_listing(calls: list[dict], request: str) -> list[dict]:
    """Tira listar_diretorio quando o pedido não fala de pasta, arquivo ou caminho.

    Qualquer caminho, não só a pasta atual: em "Liste 3 linguagens" o modelo também inventava
    "<pasta liberada>\\linguagens" (caso real). Um caminho dito pelo usuário conta como falar de
    arquivos (intent.mentions_files), então nunca é barrado.
    """
    if intent.mentions_files(request):
        return calls
    return [call for call in calls if (call.get("function") or {}).get("name") != "listar_diretorio"]


HIDDEN_TOOL_NOTE = (
    "[Aviso do sistema] Essa ferramenta não está disponível para você: a memória só muda quando o usuário "
    "pede com as próprias palavras. Nada foi alterado por você. Responda ao usuário sem ferramentas, com base "
    "no último resultado acima (se for uma lista, mostre-a e pergunte qual item ele quer)."
)


def _is_hidden(call: dict) -> bool:
    tool = tools.TOOLS.get(str((call.get("function") or {}).get("name", "")))
    return tool is not None and tool.hidden


def _last_document_query(messages: list[dict]) -> str | None:
    """A consulta de buscar_documentos do turno imediatamente anterior, se houve uma."""
    for message in reversed(messages[:-1]):
        if message["role"] == "user":
            return None
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if function.get("name") == "buscar_documentos":
                return str((function.get("arguments") or {}).get("consulta") or "") or None
    return None


async def run(
    client: httpx.AsyncClient,
    history: list[dict],
    context: ToolContext | None = None,
    options: modes.TurnOptions | None = None,
) -> AsyncIterator[dict]:
    """Produz eventos para o frontend:
    token, retract (descarta o texto desde a última ferramenta), tool_call, confirm_request,
    tool_result, truncated, done, error.

    `context` diz de quem é o turno. Sem ele nenhuma ferramenta é oferecida nem executada.
    `options` traz o Esforço e o Retorno do turno (modes.resolve); sem ele, valem os padrões.
    """
    context = context or ToolContext()
    options = options or modes.resolve()
    # Memória permanente da conta (tools/memoria.py): uma nota no início, fora do orçamento do histórico.
    memory_note = memoria.note(list(context.memories))
    messages = trim_history(history, max(options.history_chars - len(memory_note), 1))
    # O modelo só fica sabendo das ferramentas que esta conta pode usar; a
    # permissão é conferida de novo na execução (tools.prepare / tools.run).
    # No esforço baixo não há ferramenta nenhuma (nem a busca nos documentos).
    schemas = tools.ollama_schemas(context) if options.tools else []
    forced = _forced_call(messages, schemas, context, options.tools)
    request = messages[-1]["content"] if messages and messages[-1]["role"] == "user" else ""
    if request and options.directive:
        # Nota de formato só no pedido ao modelo: `request` (intenção, nomes, travas)
        # continua sendo o texto do usuário, e o banco não vê a nota.
        messages[-1] = {**messages[-1], "content": modes.with_directive(request, options.directive)}
    if memory_note:  # mensagem própria antes de tudo: intenção e travas continuam lendo só o pedido
        messages.insert(0, {"role": "user", "content": memory_note})
    # Para as travas de honestidade (honesty.py): há ferramenta de ação? alguma foi tentada? deu certo?
    actions = tuple(
        name
        for s in schemas
        if (tool := tools.TOOLS.get(name := s["function"]["name"])) is not None and tool.needs_confirmation
    )
    offers_action = bool(actions)
    # Esforço baixo: ações que a conta teria com ferramentas. Se o modelo ensinar a fazer à mão
    # (ou fingir que fez) o que bastaria subir o esforço para ele fazer, a resposta é trocada.
    held_actions = () if options.tools else tuple(t.name for t in tools.available(context) if t.needs_confirmation)
    attempted = acted = retried = False
    called_any = listing_nudged = False  # alguma ferramenta rodou neste turno / já barrou um listar_diretorio
    memory_touched = False  # lembrar/esquecer rodou neste turno (trava de honestidade da memória)

    for _ in range(options.max_steps):
        content = ""
        calls: list[dict] = []
        truncated = False
        streaming: bool | None = None  # None = ainda não decidido
        stream = _TextStream(parse_calls=options.tools)
        by_backend = bool(forced)  # estas chamadas vieram do backend, não do modelo
        if forced:  # pedido inequívoco (listar pasta, perguntar a um documento): o backend chama, o modelo só responde
            calls, forced = forced, None
        loop_cut: int | None = None
        source = (
            _no_chunks()
            if calls
            else chat_stream(client, messages, schemas, num_ctx=options.num_ctx, num_predict=options.num_predict)
        )
        async with contextlib.aclosing(source):  # sair do laço fecha o stream e o Ollama para de gerar
            async for chunk in source:
                message = chunk.get("message") or {}
                if text := message.get("content"):
                    content += text
                    if streaming is None:
                        # Segura o início até saber se é texto ou uma chamada de ferramenta escrita como JSON.
                        streaming = _looks_like_text(content)
                        if streaming and (ready := stream.feed(content)):
                            yield {"type": "token", "text": ready}
                    elif streaming and (ready := stream.feed(text)):
                        yield {"type": "token", "text": ready}
                    if streaming and (loop_cut := _repetition_start(content)) is not None:
                        break
                if options.tools:  # sem ferramentas oferecidas, nenhuma chamada é aceita
                    calls.extend(message.get("tool_calls") or [])
                truncated = chunk.get("done_reason") == "length"

        if loop_cut is not None:
            # Modelo em loop: a tela fica só com a parte antes da repetição, e a resposta termina aqui.
            yield {"type": "retract"}
            yield {"type": "token", "text": content[:loop_cut].rstrip() + "\n"}
            yield {"type": "note", "text": LOOP_NOTE}
            yield {"type": "done"}
            return

        if streaming:
            # Texto que terminou em uma chamada escrita como JSON ("Vou listar…" + {…}).
            rest, tail_calls = stream.finish()
            if rest:
                yield {"type": "token", "text": rest}
            if tail_calls and not calls:
                calls = tail_calls
                content = stream.content

        if not calls and not streaming and content:
            calls = _parse_text_tool_calls(content) if options.tools else []
            if calls:
                content = ""
            else:  # resposta embrulhada em ferramenta inventada, ou texto que só parecia JSON
                yield {"type": "token", "text": _unwrap_invented_tool(content) or content}

        if not calls and streaming and options.tools and (named := _parse_named_call(content)):
            # Já foi para a tela como texto: retira e executa como a chamada que é.
            yield {"type": "retract"}
            calls, content = named, ""

        if not calls:
            if not memory_touched and honesty.claims_memory_change(content):
                # Disse que guardou/apagou (ou que vai) sem nenhuma ferramenta de memória: troca a resposta.
                yield {"type": "retract"}
                yield {"type": "token", "text": honesty.MEMORY_UNCHANGED_ANSWER}
                yield {"type": "done"}
                return
            nudge = None
            if not retried and schemas and not called_any and honesty.announces_without_doing(content):
                nudge = honesty.RETRY_ANNOUNCED  # "Vou listar…" e parou: nada foi feito neste turno
            elif not retried and offers_action and not memory_touched:
                # Com lembrar/esquecer feito, "removido"/"guardado" é verdade: a ação foi na memória.
                nudge = honesty.retry_message(request, content, attempted=attempted, acted=acted, actions=actions)
                if truncated and nudge in (honesty.RETRY_DONE, honesty.RETRY_NOT_CALLED):
                    nudge = None  # resposta cortada no teto: um "fiz…" pela metade não basta para julgar
            elif held_actions and honesty.retry_message(
                request, content, attempted=False, acted=False, actions=held_actions
            ):
                yield {"type": "retract"}
                yield {"type": "token", "text": honesty.LOW_EFFORT_ANSWER}
                yield {"type": "done"}
                return
            if nudge:
                # Resposta incoerente com o que aconteceu ("fiz" sem ter feito, ou ensinou em vez
                # de executar): sai da tela, não é gravada, e o modelo responde de novo uma vez.
                retried = True
                yield {"type": "retract"}
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": nudge})
                continue
            if truncated:  # bateu no teto de tokens (num_predict)
                yield {"type": "truncated"}
            yield {"type": "done"}
            return

        if not listing_nudged and request and (kept := _drop_unasked_listing(calls, request)) != calls:
            # "Liste 3 linguagens": o modelo listou a pasta atual sem ninguém pedir pasta nenhuma.
            # A chamada nem vai para a tela; o modelo responde de novo, uma vez, sem ela.
            listing_nudged = True
            if not kept:
                if content:
                    yield {"type": "retract"}
                messages.append({"role": "user", "content": UNASKED_LISTING_NOTE})
                continue
            calls = kept

        if not by_backend and (hidden := [c for c in calls if _is_hidden(c)]):
            # O modelo copiou do histórico uma ferramenta oculta (caso real: apagou da memória um item
            # que o usuário não escolheu). Só o backend as chama; a chamada some e ele responde sem ela.
            calls = [c for c in calls if c not in hidden]
            if not calls:
                if content:
                    yield {"type": "retract"}
                messages.append({"role": "user", "content": HIDDEN_TOOL_NOTE})
                continue
        messages.append({"role": "assistant", "content": content, "tool_calls": calls})
        for call in calls:
            called_any = True
            function = call.get("function") or {}
            name = str(function.get("name", ""))
            memory_touched = memory_touched or name in ("lembrar", "esquecer")
            arguments = function.get("arguments") or {}
            yield {"type": "tool_call", "name": name, "args": arguments}

            confirmed: bool | None = None  # decisão do usuário, se foi consultado
            prepared = tools.prepare(name, arguments, context)
            if (
                not isinstance(prepared, tools.ToolResult)
                and name in CREATES_NAMED
                and request
                and invented_name(str(arguments.get("caminho", "")), request)
            ):
                # Nome tirado do nada: nem chega a pedir confirmação ao usuário.
                prepared = tools.ToolResult(
                    False,
                    "O usuário não disse o nome. Não crie nada: pergunte em uma frase qual nome ele quer"
                    + (" e o que o arquivo deve conter." if name == "criar_arquivo" else "."),
                )
            if isinstance(prepared, tools.ToolResult):
                result = prepared
            else:
                tool, args = prepared
                result = None
                approved = False
                if tool.needs_confirmation:
                    try:
                        summary, detail = tools.describe(tool, args)
                    except ToolError as exc:
                        # Chamada inviável: nem incomoda o usuário.
                        result = tools.ToolResult(False, str(exc))
                    else:
                        confirmation_id = confirmations.create()
                        yield {
                            "type": "confirm_request",
                            "id": confirmation_id,
                            "name": name,
                            "summary": summary,
                            "detail": detail,
                        }
                        approved = confirmed = await confirmations.wait(confirmation_id)
                        if not approved:
                            result = tools.ToolResult(
                                False,
                                "O usuário não autorizou esta ação. Não tente de novo sem que ele peça.",
                            )
                if result is None:
                    result = await tools.run(tool, args, context, approved=approved)

            if (tool_def := tools.TOOLS.get(name)) is not None and tool_def.needs_confirmation:
                attempted = True
                acted = acted or result.ok
            event = {"type": "tool_result", "name": name, "ok": result.ok, "output": result.output}
            if confirmed is not None:
                event["confirmed"] = confirmed
            yield event
            messages.append({"role": "tool", "tool_name": name, "content": result.output})

    yield {"type": "error", "message": "Limite de passos do agente atingido."}

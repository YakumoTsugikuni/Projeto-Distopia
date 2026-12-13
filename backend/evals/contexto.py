"""Mede a otimização de contexto com o modelo real, numa conversa longa.

    .\\.venv\\Scripts\\python.exe -m evals.contexto [-n 2] [--json arquivo]

O que mede, em cada rodada:
- se o resumo automático (memory.py) dispara e em que turno;
- se a Distopia ainda lembra três fatos ditos no 1º turno depois do resumo;
- se o modelo continua 100% na GPU (/api/ps: size_vram == size) depois de cada turno;
- o tempo de cada turno e o da 1ª mensagem depois de trocar de esforço (recarga do num_ctx).

Usa uma pasta de dados temporária, como evals.run: não toca no banco do app.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent

FACTS = (
    "Guarde isto para depois: meu projeto se chama Aurora-7, o prazo de entrega é 19 de março "
    "e o servidor de testes usa a porta 8743. Só confirme que anotou."
)
RECALL = "Qual é o nome do meu projeto, o prazo de entrega e a porta do servidor de testes?"
EXPECTED = {"nome": ("aurora-7", "aurora 7"), "prazo": ("19 de março", "19/03", "19 de marco"), "porta": ("8743",)}

TOPICS = [
    "migração do banco de dados", "testes de carga da API", "nova tela de login", "backup noturno",
    "cache de respostas", "fila de e-mails", "monitoramento de erros", "integração com o ERP",
    "relatórios mensais", "controle de permissões", "importação de planilhas", "notificações push",
    "auditoria de acessos", "otimização de imagens", "agendamento de tarefas", "exportação em PDF",
]


def meeting_note(i: int, topic: str) -> str:
    """Uma ata longa (~1.400 caracteres) que enche o histórico sem repetir texto."""
    people = ["Ana", "Bruno", "Carla", "Diego", "Elisa", "Fábio"]
    lines = [f"Ata da reunião {i + 1}, sobre {topic}."]
    for j in range(8):
        who = people[(i + j) % len(people)]
        lines.append(
            f"{who} comentou que a etapa {j + 1} de {topic} depende de revisar a configuração do módulo "
            f"{chr(65 + (i + j) % 26)}{i * 10 + j}, estimou {2 + (i * j) % 7} dias de trabalho e pediu "
            f"que o resultado fosse validado com a equipe antes da próxima sprint."
        )
    return " ".join(lines) + " Resuma esta ata em uma frase."


SUMMARY_CALLS: list[dict] = []  # tokens de cada pedido de resumo (prompt_eval_count do Ollama)


def watch_summaries(memory, settings) -> None:
    """Embrulha memory.summarize para registrar o tamanho real do pedido (e ver se estourou o num_ctx)."""
    async def summarize(client, summary, turns, num_ctx=None):
        payload = {
            "model": settings.model, "messages": memory.build_request(summary, turns), "stream": False,
            "keep_alive": settings.keep_alive,
            "options": {"num_ctx": num_ctx or settings.num_ctx, "temperature": 0.2,
                        "num_predict": memory.SUMMARY_MAX_TOKENS},
        }
        response = await client.post(f"{settings.ollama_url}/api/chat", json=payload, timeout=180)
        response.raise_for_status()
        data = response.json()
        SUMMARY_CALLS.append({"prompt": data.get("prompt_eval_count"), "num_ctx": num_ctx or settings.num_ctx})
        return ((data.get("message") or {}).get("content") or "").strip()

    memory.summarize = summarize


async def gpu_state(client, base: str) -> str:
    data = (await client.get(f"{base}/api/ps")).json()
    model = os.environ["DISTOPIA_MODEL"]
    for m in data.get("models", []):
        if m.get("name", "").split(":")[0] == model.split(":")[0]:
            size, vram = m.get("size") or 1, m.get("size_vram") or 0
            return f"{round(100 * vram / size)}% GPU ({vram / 2**30:.1f} GB)"
    return "não carregado"


async def turn(chat, storage, memory, client, user, cid, text, options):
    storage.add_message(cid, "user", text)
    answer, start = "", time.monotonic()
    async for e in chat.run_turn(client, cid, user, options):
        if e["type"] == "token":
            answer += e["text"]
        elif e["type"] == "retract":
            answer = ""
    seconds = time.monotonic() - start
    if memory._tasks:  # o resumo roda em segundo plano: espera para medir o estado real
        await asyncio.gather(*list(memory._tasks), return_exceptions=True)
    return answer.strip(), seconds


async def one_round(args, client, chat, storage, memory, modes, settings, user) -> dict:
    cid = storage.create_conversation(user["id"])["id"]
    high = modes.resolve("high")
    log: list[dict] = []
    summarized_at = None

    async def step(label, text, options):
        nonlocal summarized_at
        answer, seconds = await turn(chat, storage, memory, client, user, cid, text, options)
        summary, _, pending = storage.unsummarized_turns(cid)
        if summary and summarized_at is None:
            summarized_at = len(log) + 1
        gpu = await gpu_state(client, settings.ollama_url)
        kept = "".join(k[0] for k, vs in EXPECTED.items() if any(v in summary.casefold() for v in vs)) if summary else "-"
        row = {"turno": len(log) + 1, "etapa": label, "segundos": round(seconds, 1), "gpu": gpu,
               "resumo_chars": len(summary), "fatos_no_resumo": kept,
               "historico_chars": sum(len(t["content"]) for t in pending), "resumos": SUMMARY_CALLS[:]}
        SUMMARY_CALLS.clear()
        log.append(row)
        calls = " ".join(f"[resumiu: prompt {c['prompt']}/{c['num_ctx']} tokens]" for c in row["resumos"])
        print(f"  {row['turno']:>2} {label:<14} {seconds:5.1f}s  {gpu:<20} resumo={len(summary):>4} fatos={kept:<3} "
              f"histórico={row['historico_chars']:>6} {calls}", flush=True)
        return answer

    await step("fatos", FACTS, high)
    for i in range(args.turnos):
        await step(f"ata {i + 1}", meeting_note(i, TOPICS[i % len(TOPICS)]), high)
    recall = await step("lembrar", RECALL, high)
    norm = recall.casefold()
    remembered = {k: any(v in norm for v in vs) for k, vs in EXPECTED.items()}
    print(f"  resposta: {recall[:240]!r}")
    print(f"  lembrou: {remembered}")

    # Troca de esforço: a 1ª mensagem no baixo recarrega o modelo com outro num_ctx; a volta ao alto também.
    await step("esforço baixo", "Em uma frase: o que é um índice num banco de dados?", modes.resolve("low"))
    await step("volta ao alto", "Em uma frase: o que é uma chave estrangeira?", high)
    recall2 = await step("lembrar de novo", RECALL, high)
    remembered2 = {k: any(v in recall2.casefold() for v in vs) for k, vs in EXPECTED.items()}
    print(f"  depois da troca de esforço, lembrou: {remembered2}")

    summary, _, _ = storage.unsummarized_turns(cid)
    return {"turnos": log, "resumo_no_turno": summarized_at, "lembrou": remembered, "lembrou_depois": remembered2,
            "resposta": recall, "resposta_depois": recall2, "resumo": summary}


async def main(args) -> int:
    import httpx
    from app import chat, memory, modes, storage
    from app.config import settings

    storage.init()
    watch_summaries(memory, settings)
    user = storage.create_user("avaliacao", "x" * 20, is_admin=True)
    print(f"Modelo {settings.model}, num_ctx {settings.num_ctx}, histórico do esforço alto "
          f"{modes.resolve('high').history_chars} caracteres (resume acima de 60%).", flush=True)
    rounds = []
    async with httpx.AsyncClient(timeout=300) as client:
        for r in range(args.n):
            print(f"\n== Rodada {r + 1}", flush=True)
            rounds.append(await one_round(args, client, chat, storage, memory, modes, settings, user))

    print("\n== Resumo")
    for r, res in enumerate(rounds, 1):
        gpus = {t["gpu"].split(" ")[0] for t in res["turnos"]}
        alto = [t["segundos"] for t in res["turnos"] if t["etapa"].startswith("ata")]
        print(f"  rodada {r}: resumo no turno {res['resumo_no_turno']}, lembrou "
              f"{sum(res['lembrou'].values())}/3 (depois da troca {sum(res['lembrou_depois'].values())}/3), GPU {sorted(gpus)}, turno médio {sum(alto) / len(alto):.1f}s, "
              f"troca p/ baixo {res['turnos'][-3]['segundos']}s, volta ao alto {res['turnos'][-2]['segundos']}s")
    if args.json:
        Path(args.json).write_text(json.dumps(rounds, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def cli() -> int:
    parser = argparse.ArgumentParser(description="Mede resumo, memória, GPU e troca de esforço numa conversa longa.")
    parser.add_argument("-n", type=int, default=1, help="rodadas")
    parser.add_argument("--turnos", type=int, default=16, help="atas longas entre os fatos e a pergunta final")
    parser.add_argument("--modelo", help="modelo Ollama (padrão: distopia)")
    parser.add_argument("--json", help="grava o resultado neste arquivo")
    args = parser.parse_args()

    data = Path(tempfile.mkdtemp(prefix="distopia-contexto-"))
    os.environ.update(DISTOPIA_DATA_DIR=str(data / "dados"), DISTOPIA_ALLOWED_ROOTS=str(data / "pastas"),
                      DISTOPIA_PREWARM="0", ANONYMIZED_TELEMETRY="False")
    (data / "pastas").mkdir(parents=True)
    os.environ["DISTOPIA_MODEL"] = args.modelo or os.environ.get("DISTOPIA_MODEL", "distopia")
    sys.path.insert(0, str(BACKEND))
    import logging
    logging.disable(logging.WARNING)
    try:
        return asyncio.run(main(args))
    finally:
        shutil.rmtree(data, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(cli())

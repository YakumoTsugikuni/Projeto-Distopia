"""Ferramenta procurar (somente leitura): acha pastas e arquivos pelo nome em todas as pastas liberadas."""
from __future__ import annotations

import os
import time
import unicodedata
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..config import settings
from . import listar_diretorio
from .sandbox import ToolError, is_sensitive

MAX_RESULTS = 30
PREVIEW_ENTRIES = 25  # itens do conteúdo mostrados quando o nome bate exatamente com uma pasta
MAX_DEPTH = 8
MAX_DIRS = 20_000  # pastas visitadas por busca
TIME_LIMIT = 5.0  # segundos
# Pastas enormes e sem interesse para o usuário: não são varridas (nem aparecem).
SKIPPED_DIRS = {"node_modules", ".venv", "venv", "__pycache__", "site-packages", ".cache", ".mypy_cache", ".pytest_cache"}


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nome: str = Field(min_length=1, max_length=100, description="Nome ou parte do nome a procurar (sem caminho).")
    tipo: Literal["pasta", "arquivo", "tudo"] = Field(default="tudo", description="O que procurar.")


def _norm(text: str) -> str:
    """Sem acentos e sem diferença de maiúsculas: 'Área' acha 'area'."""
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn").casefold()


def _distinct_roots(roots: tuple[Path, ...]) -> list[Path]:
    """Raízes aninhadas seriam varridas duas vezes: fica só a mais externa."""
    return [r for r in roots if not any(o != r and r.is_relative_to(o) for o in roots)]


def search(args: Args, roots: tuple[Path, ...] | None = None) -> tuple[list[tuple[bool, Path]], bool]:
    """Devolve ([(é_pasta, caminho)], incompleta). Ordem: nome exato primeiro, depois pastas, depois mais rasos."""
    roots = settings.allowed_roots if roots is None else roots
    if not roots:
        raise ToolError("Nenhuma pasta permitida está configurada.")
    needle = _norm(args.nome.strip().strip("\\/"))
    if not needle or any(sep in needle for sep in ("/", "\\")):
        raise ToolError("Informe só o nome (ou parte dele), sem caminho.")

    found: list[tuple[bool, Path]] = []
    visited, deadline, partial = 0, time.monotonic() + TIME_LIMIT, False
    for root in _distinct_roots(roots):  # raízes aninhadas já aparecem na varredura da externa
        if not root.is_dir():
            continue
        if args.tipo != "arquivo" and needle in _norm(root.name):  # a própria pasta liberada ("Desktop")
            found.append((True, root))
        for current, dirs, files in os.walk(root, onerror=lambda _e: None):
            visited += 1
            if visited > MAX_DIRS or time.monotonic() > deadline:
                partial = True
                break
            here = Path(current)
            depth = len(here.relative_to(root).parts)
            dirs[:] = [
                d for d in dirs
                if d.lower() not in SKIPPED_DIRS and not is_sensitive((here / d).relative_to(root))
            ]
            if args.tipo != "arquivo":
                found += [(True, here / d) for d in dirs if needle in _norm(d)]
            if args.tipo != "pasta":
                found += [
                    (False, here / f) for f in files
                    if needle in _norm(f) and not is_sensitive((here / f).relative_to(root))
                ]
            if depth >= MAX_DEPTH:
                dirs[:] = []
        if partial:
            break

    found.sort(key=lambda item: (_norm(item[1].name) != needle, not item[0], len(item[1].parts), str(item[1]).lower()))
    return found, partial


def run(args: Args) -> str:
    found, partial = search(args)
    note = " (busca interrompida por limite de tempo/tamanho; resultados parciais)" if partial else ""
    if not found:
        places = "; ".join(str(r) for r in settings.allowed_roots)
        return f"Nada com '{args.nome}' no nome foi encontrado nas pastas liberadas ({places}){note}."
    lines = [f"{len(found)} resultado(s) para '{args.nome}'{note}:"]
    for is_dir, path in found[:MAX_RESULTS]:
        lines.append(f"[{'PASTA' if is_dir else 'ARQUIVO'}] {path}")
    if len(found) > MAX_RESULTS:
        lines.append(f"... e mais {len(found) - MAX_RESULTS}. Peça um nome mais específico.")
    is_dir, best = found[0]
    if is_dir and _norm(best.name) == _norm(args.nome.strip()):
        # Já traz o começo do conteúdo: o modelo pequeno costuma parar aqui (ou inventar)
        # em vez de chamar listar_diretorio numa segunda rodada.
        try:
            listing = listar_diretorio.run(listar_diretorio.Args(caminho=str(best))).splitlines()
        except ToolError:
            listing = []
        if listing:
            shown = listing[1 : PREVIEW_ENTRIES + 1]
            more = len(listing) - 1 - len(shown)
            lines += ["", f"Conteúdo de {best}:", *shown]
            if more > 0:
                lines.append(f"... e mais {more} itens.")
    return "\n".join(lines)

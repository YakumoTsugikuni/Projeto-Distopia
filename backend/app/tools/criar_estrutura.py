"""Ferramenta criar_estrutura (escrita — só executa após confirmação do usuário).

Monta a estrutura de um projeto de uma vez: várias pastas e arquivos VAZIOS numa
chamada só, com uma única autorização que mostra a árvore inteira. Sem ela, o
modelo precisava de uma chamada (e uma confirmação) por item, estourava o limite
de passos e acabava só desenhando a árvore no texto.

Nunca sobrescreve: o que já existe é mantido e aparece como "já existia".
"""
from __future__ import annotations

from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, Field

from .sandbox import ToolError, reject_placeholder, resolve_path

MAX_ITEMS = 200
MAX_DETAIL_LINES = 60


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raiz: str = Field(
        max_length=500,
        description="Pasta onde a estrutura será criada (existente ou nova). Caminho absoluto ou relativo.",
    )
    itens: list[str] = Field(
        min_length=1,
        max_length=MAX_ITEMS,
        description=(
            "Todos os caminhos da estrutura, relativos à raiz, um por item. Pasta termina com '/'; "
            "o resto vira arquivo vazio. Pastas intermediárias são criadas sozinhas."
        ),
    )


def _clean(item: str) -> tuple[PurePosixPath, bool]:
    """(caminho relativo normalizado, é pasta?). Recusa caminho absoluto ou que sobe de nível."""
    raw = item.strip().replace("\\", "/")
    # Tolera o modelo copiar a árvore desenhada ("├── app.js", "│   └── src/").
    raw = raw.lstrip("│|├└─-*  \t").strip()
    is_dir = raw.endswith("/")
    path = PurePosixPath(raw.strip("/"))
    if not raw.strip("/") or path.is_absolute() or ":" in raw or ".." in path.parts:
        raise ToolError(f"Caminho inválido na estrutura: {item!r}. Use caminhos relativos à raiz, sem '..'.")
    reject_placeholder(raw)
    return path, is_dir


def _plan(args: Args) -> tuple[Path, list[tuple[Path, bool]]]:
    """(raiz resolvida, [(caminho absoluto, é pasta)]) sem repetições, pastas antes dos arquivos."""
    reject_placeholder(args.raiz)
    root = resolve_path(args.raiz)
    if root.is_file():
        raise ToolError(f"A raiz {root} é um arquivo, não uma pasta.")
    entries: dict[Path, bool] = {}
    for item in args.itens:
        relative, is_dir = _clean(item)
        target = resolve_path(str(root / Path(*relative.parts)))  # continua dentro das pastas permitidas
        # Pastas intermediárias também entram, para a árvore mostrada ser fiel.
        for parent in reversed(relative.parents[:-1]):
            entries.setdefault(root / Path(*parent.parts), True)
        if entries.get(target) is False and is_dir or entries.get(target) is True and not is_dir:
            raise ToolError(f"{relative} aparece como pasta e como arquivo na estrutura.")
        entries[target] = is_dir
    for path, is_dir in entries.items():
        if path.exists() and path.is_dir() != is_dir:
            kind = "uma pasta" if path.is_dir() else "um arquivo"
            raise ToolError(f"Já existe {kind} em {path}; a estrutura pede o contrário.")
    ordered = sorted(entries.items(), key=lambda e: (e[0].parts, not e[1]))
    return root, ordered


def _tree(root: Path, entries: list[tuple[Path, bool]]) -> list[str]:
    lines = []
    for path, is_dir in entries:
        relative = path.relative_to(root)
        mark = "" if not path.exists() else "  (já existe)"
        lines.append("  " * (len(relative.parts) - 1) + relative.name + ("/" if is_dir else "") + mark)
    return lines


def describe(args: Args) -> tuple[str, str]:
    root, entries = _plan(args)
    new = [(p, d) for p, d in entries if not p.exists()]
    folders = sum(1 for _, d in new if d)
    files = len(new) - folders
    if not new:
        raise ToolError(f"Tudo isso já existe em {root}. Nada a criar.")
    lines = _tree(root, entries)
    if len(lines) > MAX_DETAIL_LINES:
        lines = lines[:MAX_DETAIL_LINES] + [f"… e mais {len(lines) - MAX_DETAIL_LINES} itens"]
    summary = f"Criar estrutura em {root}: {folders} pasta(s) e {files} arquivo(s) vazio(s)"
    return summary, "\n".join(lines)


def run(args: Args) -> str:
    root, entries = _plan(args)
    created_dirs = created_files = existing = 0
    try:
        root.mkdir(parents=True, exist_ok=True)
        for path, is_dir in entries:
            if path.exists():
                existing += 1
            elif is_dir:
                path.mkdir(parents=True)
                created_dirs += 1
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "x", encoding="utf-8"):  # "x": nunca sobrescreve
                    pass
                created_files += 1
    except FileExistsError as exc:
        raise ToolError(f"Algo foi criado nesse caminho depois da confirmação: {exc.filename}") from exc
    except OSError as exc:
        raise ToolError(f"Não foi possível criar a estrutura em {root}: {exc.strerror}") from exc
    kept = f" Já existiam: {existing}." if existing else ""
    return f"Estrutura criada em {root}: {created_dirs} pasta(s) e {created_files} arquivo(s) vazio(s).{kept}"

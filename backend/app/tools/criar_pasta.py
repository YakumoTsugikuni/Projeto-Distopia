"""Ferramenta criar_pasta (escrita - executa apos confirmacao do usuario)."""
from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .sandbox import ToolError, reject_placeholder, resolve_path


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")

    caminho: str = Field(
        max_length=500,
        description="Pasta a criar. Caminho absoluto ou relativo a uma pasta permitida.",
    )


def _missing_folders(path: Path) -> list[Path]:
    missing = []
    for parent in reversed(path.parents):
        if parent.exists():
            continue
        missing.append(parent)
    if not path.exists():
        missing.append(path)
    return list(dict.fromkeys(missing))


def _target(args: Args) -> Path:
    reject_placeholder(args.caminho)
    path = resolve_path(args.caminho)
    if path.is_file():
        raise ToolError(f"Já existe um arquivo com esse nome: {path}")
    if path.is_dir():
        # Sem isso a interface pedia autorização para "criar" uma pasta que já existe.
        raise ToolError(f"A pasta {path} já existe. Se o usuário quer uma pasta nova dentro dela, "
                        "pergunte o nome em uma frase.")
    return path


def describe(args: Args) -> tuple[str, str]:
    path = _target(args)
    folders = _missing_folders(path)
    return f"Criar a pasta {path}", f"Pastas novas: {len(folders)}"


def run(args: Args) -> str:
    path = _target(args)
    folders = _missing_folders(path)
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ToolError(f"A pasta já existe ou o caminho conflita com um arquivo: {path}") from exc
    except OSError as exc:
        raise ToolError(f"Não foi possível criar {path}: {exc.strerror}") from exc
    return f"Pasta criada: {path}. Pastas novas: {len(folders)}."

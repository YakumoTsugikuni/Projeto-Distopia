"""Cria distopia.exe na raiz do projeto: o CLI como programa de verdade.

    .\\.venv\\Scripts\\python.exe instalar_cli.py      (rode de novo se mover o projeto ou recriar o .venv)

Por que um .exe e não só o distopia.cmd: arquivo em lotes do Windows pergunta "Deseja finalizar o
arquivo em lotes (S/N)?" a cada Ctrl+C. O .exe é o mesmo lançador que o pip usa nos comandos
instalados (distlib, que vem dentro do pip): chama o Python deste .venv com o distopia_cli.py.
Com a raiz do projeto no PATH, "distopia" acha o .exe antes do .cmd.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from pip._vendor.distlib.scripts import ScriptMaker

BACKEND = Path(__file__).resolve().parent
ROOT = BACKEND.parent


def main() -> int:
    if sys.prefix == sys.base_prefix:
        sys.exit("Rode com o Python do .venv: .\\.venv\\Scripts\\python.exe instalar_cli.py")
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "distopia.py"
        script.write_text(
            "#!python\n"  # sem isso o distlib só copia o .py em vez de gerar o .exe
            "import sys\n"
            f"sys.path.insert(0, {str(BACKEND)!r})\n"
            "from distopia_cli import main\n"
            "sys.exit(main())\n",
            encoding="utf-8",
        )
        maker = ScriptMaker(tmp, str(ROOT))
        maker.executable = sys.executable  # o python.exe do .venv
        maker.variants = {""}
        made = maker.make("distopia.py")
    for path in made:
        print(f"Criado: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

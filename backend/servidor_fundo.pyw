"""Servidor da Distopia em segundo plano (sem janela), para a tarefa de login.

Rode com pythonw.exe (ver servidor-no-login.ps1). Sem console, a saída vai para
%LOCALAPPDATA%\\Distopia\\servidor.log.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = Path(os.environ.get("LOCALAPPDATA", HERE)) / "Distopia" / "servidor.log"
LOG.parent.mkdir(parents=True, exist_ok=True)
# pythonw não tem stdout/stderr; sem isso o log do uvicorn se perde (ou quebra).
sys.stdout = sys.stderr = open(LOG, "a", encoding="utf-8", buffering=1)

os.chdir(HERE)  # o backend/.env é lido a partir daqui
sys.path.insert(0, str(HERE))

from app.__main__ import main  # noqa: E402

main()

"""Atalho do servidor MCP que funciona de qualquer pasta (clientes MCP nem sempre
deixam escolher o diretório de trabalho):

    <projeto>\\backend\\.venv\\Scripts\\python.exe <projeto>\\backend\\distopia_mcp.py --usuario NOME
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.mcp_server import main  # noqa: E402

if __name__ == "__main__":
    main(sys.argv[1:])

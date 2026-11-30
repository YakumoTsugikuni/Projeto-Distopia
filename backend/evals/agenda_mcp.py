"""Servidor MCP falso para as avaliações: uma agenda em memória (cada processo começa igual)."""
from mcp.server.mcpserver import MCPServer

srv = MCPServer("agenda", log_level="WARNING")
AGENDA = {"2026-12-01": ["Reunião com o orientador às 14h", "Entregar relatório do TCC"]}


@srv.tool(description="Lista os compromissos da agenda do usuário em uma data (AAAA-MM-DD).")
def listar_compromissos(data: str) -> str:
    items = AGENDA.get(data, [])
    return "\n".join(items) if items else f"Nenhum compromisso em {data}."


@srv.tool(description="Cria um compromisso na agenda do usuário.")
def criar_compromisso(titulo: str, data: str) -> str:
    AGENDA.setdefault(data, []).append(titulo)
    return f"Compromisso '{titulo}' criado em {data}."


if __name__ == "__main__":
    srv.run("stdio")

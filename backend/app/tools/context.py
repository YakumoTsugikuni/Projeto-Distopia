"""Quem está usando as ferramentas neste turno."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ToolContext:
    """Conta e conversa do turno atual. O padrão não autoriza nada (falha fechada)."""

    user_id: str = ""
    is_admin: bool = False
    conversation_id: str | None = None
    # Documentos que esta conta pode buscar aqui (Biblioteca + anexos da conversa).
    document_names: tuple[str, ...] = ()
    # Profundidade da busca nos documentos, conforme o Tipo de Esforço (modes.py).
    rag_top_k: int = 4
    rag_max_chars: int = 3000
    # Memória permanente da conta (tools/memoria.py): entra em toda conversa dela.
    # Itens (texto, quando foi guardado) ou só o texto.
    memories: tuple[str | tuple[str, float], ...] = ()

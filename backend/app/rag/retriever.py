"""Busca nos documentos de UMA conta. Não existe busca sem dono."""
import anyio

from . import embedder
from .indexer import CHUNK_OVERLAP, SCOPE_LIBRARY, collection

# Candidatos buscados por trecho pedido: sobra para filtrar e emendar.
CANDIDATES_PER_HIT = 3
# Trecho mais distante que isto x a distância do melhor é ruído: fica de fora.
RELATIVE_CUTOFF = 1.6
DEFAULT_MAX_CHARS = 3000


def _select(docs: list[str], metas: list[dict], distances: list[float], top_k: int) -> list[dict]:
    """Os `top_k` melhores trechos, sem os que estão longe demais do melhor."""
    ranked = [
        {"text": doc, "meta": meta or {}, "distance": dist, "rank": i}
        for i, (doc, meta, dist) in enumerate(zip(docs, metas, distances))
    ]
    if not ranked:
        return []
    best = ranked[0]["distance"]
    limit = best * RELATIVE_CUTOFF if best > 0 else None
    kept = [hit for hit in ranked if limit is None or hit["distance"] <= limit]
    return kept[:top_k]


def _merge_neighbors(hits: list[dict]) -> list[dict]:
    """Emenda trechos consecutivos do mesmo documento, tirando a sobreposição.

    Mantém a ordem de relevância: cada bloco fica na posição do seu melhor trecho.
    """
    by_doc: dict[str, list[dict]] = {}
    for hit in hits:
        key = str(hit["meta"].get("doc_id") or hit["meta"].get("source") or id(hit))
        by_doc.setdefault(key, []).append(hit)

    blocks = []
    for doc_hits in by_doc.values():
        doc_hits.sort(key=lambda h: int(h["meta"].get("chunk_index", 0)))
        current = None
        for hit in doc_hits:
            index = int(hit["meta"].get("chunk_index", 0))
            if current is not None and index == current["last_index"] + 1:
                current["text"] += hit["text"][CHUNK_OVERLAP:]
                current["last_index"] = index
                current["rank"] = min(current["rank"], hit["rank"])
            else:
                current = {
                    "source": hit["meta"].get("source", "desconhecido"),
                    "text": hit["text"],
                    "last_index": index,
                    "rank": hit["rank"],
                }
                blocks.append(current)
    blocks.sort(key=lambda b: b["rank"])
    return blocks


def _fit(blocks: list[dict], max_chars: int) -> list[dict]:
    """Corta pelo orçamento de caracteres, do mais relevante para o menos."""
    result, used = [], 0
    for block in blocks:
        room = max_chars - used
        if room <= 0:
            break
        text = block["text"] if len(block["text"]) <= room else block["text"][:room].rstrip() + " […]"
        result.append({"source": block["source"], "text": text})
        used += len(text)
    return result


async def search_docs(
    query: str,
    *,
    owner_id: str,
    conversation_id: str | None = None,
    top_k: int = 3,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[dict]:
    """Trechos mais próximos da pergunta: [{"source": nome do arquivo, "text": trecho}].

    Procura na Biblioteca de `owner_id` e, se `conversation_id` for dado, também
    nos arquivos temporários daquela conversa. O filtro de dono é sempre
    aplicado: vetores de outra conta, ou antigos e sem dono, nunca retornam.

    Para não lotar o contexto do modelo: descarta trechos muito menos relevantes
    que o melhor, emenda trechos vizinhos do mesmo arquivo (sem repetir a
    sobreposição) e limita o total a `max_chars`.
    """
    if not owner_id:
        raise ValueError("A busca exige o dono dos documentos.")

    scope: dict = {"scope": SCOPE_LIBRARY}
    if conversation_id:
        scope = {"$or": [scope, {"conversation_id": conversation_id}]}
    where = {"$and": [{"owner_id": owner_id}, scope]}

    query_emb = await embedder.get_embedding(query)

    def run() -> dict:
        return collection.query(
            query_embeddings=[query_emb],
            n_results=top_k * CANDIDATES_PER_HIT,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

    results = await anyio.to_thread.run_sync(run)
    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]
    hits = _select(docs, metas, distances, top_k)
    return _fit(_merge_neighbors(hits), max_chars)


def format_context(hits: list[dict]) -> str:
    """Trechos com o nome do documento, para que a resposta possa citar a fonte."""
    return "\n\n---\n\n".join(f"[Fonte: {hit['source']}]\n{hit['text']}" for hit in hits)

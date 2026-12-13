"""Otimização de contexto: resumo de conversas longas e trechos de documentos enxutos."""
import asyncio
import json
import unittest

import httpx

from app import memory, storage
from app.config import settings
from app.rag import retriever
from app.rag.indexer import CHUNK_OVERLAP

storage.init()
USER = storage.create_user("memoria", "sem-senha")


def long_conversation(turns: int, size: int) -> str:
    conv = storage.create_conversation(USER["id"])
    for i in range(turns):
        role = "user" if i % 2 == 0 else "assistant"
        storage.add_message(conv["id"], role, f"{role}-{i} " + "x" * size)
    return conv["id"]


def fake_summarizer(reply: str):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": reply}, "done": True})

    return httpx.MockTransport(handler), seen


def summarize_now(cid: str, reply: str = "- o usuário prefere Java"):
    transport, seen = fake_summarizer(reply)

    async def go():
        async with httpx.AsyncClient(transport=transport) as client:
            return await memory.maybe_summarize(client, cid)

    return asyncio.run(go()), seen


class PlanFoldTest(unittest.TestCase):
    def turns(self, roles, size):
        return [{"role": r, "content": "x" * size, "last_id": i + 1} for i, r in enumerate(roles)]

    def test_short_conversation_is_left_alone(self):
        self.assertIsNone(memory.plan_fold("", self.turns(["user", "assistant"] * 3, 100)))

    def test_cut_keeps_recent_turns_and_starts_on_user(self):
        size = memory.SUMMARIZE_AT // 6
        turns = self.turns(["user", "assistant"] * 6, size)
        fold = memory.plan_fold("", turns)
        self.assertIsNotNone(fold)
        self.assertEqual(turns[fold]["role"], "user")  # o histórico restante começa por pergunta
        self.assertGreaterEqual(len(turns) - fold, memory.MIN_RECENT_TURNS)
        kept = sum(len(t["content"]) for t in turns[fold:])
        self.assertLessEqual(kept, memory.KEEP_RECENT + size * 2)

    def test_never_folds_the_last_exchange(self):
        huge = memory.SUMMARIZE_AT * 2
        self.assertIsNone(memory.plan_fold("", self.turns(["user", "assistant"], huge)))


class MergeSummaryTest(unittest.TestCase):
    def test_sections_merge_without_duplicates(self):
        first = "Fatos do usuário:\n- prazo 19 de março\nAssuntos:\n- login"
        merged = memory.merge_summary(first, "**Fatos do usuário:**\n- prazo 19 de março\n- porta 8743\nAssuntos:\n- cache")
        self.assertEqual(merged, "Fatos do usuário:\n- prazo 19 de março\n- porta 8743\nAssuntos:\n- login\n- cache")

    def test_text_without_headers_counts_as_topics(self):
        self.assertEqual(memory.merge_summary("", "o usuário prefere Java"), "Assuntos:\n- o usuário prefere Java")

    def test_over_the_limit_old_topics_go_first_and_facts_stay(self):
        facts = "Fatos do usuário:\n- porta 8743\nAssuntos:\n"
        old = facts + "\n".join(f"- assunto antigo {i} " + "z" * 80 for i in range(60))
        merged = memory.merge_summary(old, "Assuntos:\n- assunto novo")
        self.assertLessEqual(len(merged), memory.MAX_SUMMARY_CHARS)
        self.assertIn("- porta 8743", merged)
        self.assertIn("- assunto novo", merged)
        self.assertNotIn("assunto antigo 0 ", merged)


class SummaryTest(unittest.TestCase):
    def test_long_conversation_gets_summarized_and_context_shrinks(self):
        cid = long_conversation(12, memory.SUMMARIZE_AT // 8)
        before = storage.context_messages(cid)
        saved, seen = summarize_now(cid)
        self.assertTrue(saved)

        # O pedido de resumo usa prompt próprio (não a persona) e o mesmo num_ctx das conversas.
        request = seen[0]
        self.assertEqual(request["messages"][0], {"role": "system", "content": memory.SYSTEM_PROMPT})
        self.assertIn("user-0", request["messages"][1]["content"])
        self.assertEqual(request["options"]["num_ctx"], settings.num_ctx)
        self.assertNotIn("tools", request)

        after = storage.context_messages(cid)
        self.assertLess(len(after), len(before))
        self.assertEqual(after[0]["role"], "user")
        self.assertTrue(after[0]["content"].startswith("[Resumo automático"))
        self.assertIn("o usuário prefere Java", after[0]["content"])
        # A última troca continua inteira e as mensagens resumidas saíram.
        self.assertEqual(after[-1], before[-1])
        self.assertNotIn("user-0 ", "\n".join(m["content"] for m in after))
        # O histórico completo continua no banco para a interface.
        self.assertEqual(len(storage.get_messages(cid, limit=100)[0]), 12)

    def test_second_summary_builds_on_the_first(self):
        cid = long_conversation(12, memory.SUMMARIZE_AT // 8)
        summarize_now(cid, "RESUMO-1")
        for i in range(12, 24):
            storage.add_message(cid, "user" if i % 2 == 0 else "assistant", f"m{i} " + "y" * (memory.SUMMARIZE_AT // 8))
        saved, seen = summarize_now(cid, "RESUMO-2")
        self.assertTrue(saved)
        self.assertIn("RESUMO-1", seen[0]["messages"][1]["content"])
        self.assertIn("RESUMO-2", storage.context_messages(cid)[0]["content"])

    def test_previous_summary_is_kept_word_for_word(self):
        # Caso real (evals/contexto.py): ao reescrever o resumo, o 7B jogava fora os fatos do início.
        cid = long_conversation(12, memory.SUMMARIZE_AT // 8)
        summarize_now(cid, "Fatos do usuário:\n- projeto Aurora-7, porta 8743\nAssuntos:\n- atas de reunião")
        for i in range(12, 24):
            storage.add_message(cid, "user" if i % 2 == 0 else "assistant", f"m{i} " + "y" * (memory.SUMMARIZE_AT // 8))
        summarize_now(cid, "Fatos do usuário:\n- nenhum\nAssuntos:\n- backup noturno")
        summary = storage.context_messages(cid)[0]["content"]
        self.assertIn("- projeto Aurora-7, porta 8743", summary)
        self.assertIn("- atas de reunião", summary)
        self.assertIn("- backup noturno", summary)
        self.assertNotIn("nenhum", summary)

    def test_low_effort_turn_does_not_summarize(self):
        # Com o orçamento do esforço baixo, uma mensagem resumia quase tudo e encolhia a memória.
        cid = long_conversation(12, memory.SUMMARIZE_AT // 8)
        transport, seen = fake_summarizer("- x")

        async def go(num_ctx):
            async with httpx.AsyncClient(transport=transport) as client:
                return await memory.maybe_summarize(client, cid, num_ctx)

        self.assertFalse(asyncio.run(go(4096)))
        self.assertEqual(seen, [])
        self.assertTrue(asyncio.run(go(8192)))
        self.assertEqual(seen[0]["options"]["num_ctx"], 8192)

    def test_short_conversation_does_not_call_the_model(self):
        cid = long_conversation(4, 50)
        saved, seen = summarize_now(cid)
        self.assertFalse(saved)
        self.assertEqual(seen, [])

    def test_stale_summary_is_not_written(self):
        cid = long_conversation(2, 10)
        self.assertTrue(storage.set_summary(cid, "a", 1, 0))
        self.assertFalse(storage.set_summary(cid, "b", 2, 0))  # marcador mudou no meio
        self.assertIn("a", storage.context_messages(cid)[0]["content"])

    def test_model_failure_keeps_full_history(self):
        cid = long_conversation(12, memory.SUMMARIZE_AT // 8)
        before = storage.context_messages(cid)
        transport = httpx.MockTransport(lambda request: httpx.Response(500, text="ocupado"))

        async def go():
            async with httpx.AsyncClient(transport=transport) as client:
                memory.schedule(client, cid)
                await asyncio.gather(*memory._tasks)

        asyncio.run(go())
        self.assertEqual(storage.context_messages(cid), before)
        self.assertNotIn(cid, memory._running)


class RetrieverShapingTest(unittest.TestCase):
    def hit(self, doc, index, distance, text):
        return text, {"doc_id": doc, "source": f"{doc}.pdf", "chunk_index": index}, distance

    def shape(self, hits, top_k=4, max_chars=retriever.DEFAULT_MAX_CHARS):
        docs, metas, dists = zip(*hits) if hits else ((), (), ())
        selected = retriever._select(list(docs), list(metas), list(dists), top_k)
        return retriever._fit(retriever._merge_neighbors(selected), max_chars)

    def test_neighbors_are_joined_without_repeating_the_overlap(self):
        a = "A" * (600 - CHUNK_OVERLAP) + "O" * CHUNK_OVERLAP
        b = "O" * CHUNK_OVERLAP + "B" * (600 - CHUNK_OVERLAP)
        result = self.shape([self.hit("d", 1, 0.2, b), self.hit("d", 0, 0.3, a)])
        self.assertEqual(result, [{"source": "d.pdf", "text": a + "B" * (600 - CHUNK_OVERLAP)}])

    def test_far_hits_are_dropped(self):
        result = self.shape([self.hit("d", 0, 0.2, "perto"), self.hit("e", 5, 0.9, "longe")])
        self.assertEqual([r["text"] for r in result], ["perto"])

    def test_budget_and_relevance_order(self):
        result = self.shape(
            [self.hit("d", 0, 0.20, "1" * 2000), self.hit("e", 0, 0.21, "2" * 2000), self.hit("f", 0, 0.22, "3" * 2000)],
            max_chars=3000,
        )
        self.assertEqual([r["source"] for r in result], ["d.pdf", "e.pdf"])
        self.assertLessEqual(sum(len(r["text"]) for r in result), 3000 + len(" […]"))
        self.assertTrue(result[1]["text"].endswith("[…]"))

    def test_empty(self):
        self.assertEqual(self.shape([]), [])


if __name__ == "__main__":
    unittest.main()

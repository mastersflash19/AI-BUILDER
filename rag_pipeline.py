"""
rag_pipeline.py

STAGE 3: wiring retrieval and generation together.

This is where grounding lives — the same lesson from your agent project
(hallucination fixed by strengthening the system prompt + giving the
model enough context) applies directly here. A RAG system without a
strict grounding instruction will still happily hallucinate an answer
even when the retrieved chunks don't contain it.
"""

from vector_store import VectorStore
from llm_client import LLMClient


GROUNDING_SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the \
provided context. Follow these rules strictly:

1. Only use information found in the context below to answer.
2. If the context does not contain enough information to answer the \
question, say "I don't have enough information in the provided documents \
to answer that" — do NOT guess or use outside knowledge.
3. When you use information from the context, be specific and accurate — \
do not paraphrase numbers, dates, or names incorrectly.
4. Keep answers concise and directly relevant to the question asked.
"""


class RAGPipeline:
    def __init__(self, vector_store: VectorStore, llm_client: LLMClient):
        self.store = vector_store
        self.llm = llm_client

    def answer(self, question: str, top_k: int = 3) -> dict:
        """
        Full RAG flow: retrieve relevant chunks, build a grounded prompt,
        generate an answer.

        Returns a dict with the answer AND the retrieved chunks, so the UI
        can show sources — never hide what the model based its answer on.
        """
        retrieved = self.store.query(question, top_k=top_k)

        if not retrieved:
            return {
                "answer": "No documents have been indexed yet. Upload a document first.",
                "sources": [],
            }

        # Build the context block from retrieved chunks
        context_parts = []
        for i, r in enumerate(retrieved):
            context_parts.append(f"[Chunk {i} from {r['source']}]\n{r['text']}")
        context = "\n\n".join(context_parts)

        user_prompt = f"""Context:
{context}

Question: {question}

Answer the question using only the context above."""

        answer = self.llm.generate(GROUNDING_SYSTEM_PROMPT, user_prompt)

        return {
            "answer": answer,
            "sources": retrieved,
        }
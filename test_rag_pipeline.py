"""
test_rag_pipeline.py

RUN THIS THIRD, after test_chunking.py and test_retrieval.py.

This tests the FULL pipeline — retrieval + LLM generation — from the
terminal, before adding the GUI layer. Same reasoning as before: isolate
problems here first, so if the GUI misbehaves later you already know
the core logic works.

Usage:
    py test_rag_pipeline.py path\\to\\document.txt
"""

import sys
from chunking import chunk_by_paragraph
from vector_store import VectorStore
from llm_client import LLMClient
from rag_pipeline import RAGPipeline


def main():
    if len(sys.argv) < 2:
        print("Usage: py test_rag_pipeline.py path\\to\\document.txt")
        return

    file_path = sys.argv[1]
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    print("Chunking document...")
    chunks = chunk_by_paragraph(text, max_chunk_size=500)
    print(f"Created {len(chunks)} chunks.")

    print("Embedding and storing chunks...")
    store = VectorStore(persist_dir="./test_chroma_db")
    store.add_chunks(chunks, source_name=file_path)
    print(f"Stored. Collection now has {store.count()} chunks total.")

    llm = LLMClient()
    pipeline = RAGPipeline(store, llm)

    print("\nType a question. Type 'quit' to exit.\n")

    while True:
        question = input("Question: ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue

        result = pipeline.answer(question)

        print(f"\n--- Answer ---")
        print(result["answer"])

        print(f"\n--- Grounded in {len(result['sources'])} chunk(s) ---")
        for i, src in enumerate(result["sources"]):
            print(f"[{i}] distance={src['distance']:.4f} — {src['text'][:100]}...")
        print()


if __name__ == "__main__":
    main()
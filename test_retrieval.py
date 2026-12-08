"""
test_retrieval.py

RUN THIS SECOND, after test_chunking.py, and BEFORE you touch the LLM.

This is the "inspect before running" habit that already caught bugs in
your agent project — applied here. If retrieval is broken, no amount of
good prompting will fix the final answer. Garbage in, garbage out.

Usage:
    py test_retrieval.py path/to/your_document.txt

Then it'll drop you into a loop where you can type questions and see
which chunks come back, WITHOUT any LLM involved yet.
"""

import sys
from chunking import chunk_by_paragraph
from vector_store import VectorStore


def main():
    if len(sys.argv) < 2:
        print("Usage: py test_retrieval.py path/to/document.txt")
        return

    file_path = sys.argv[1]
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    print("Chunking document...")
    chunks = chunk_by_paragraph(text, max_chunk_size=500)
    print(f"Created {len(chunks)} chunks.")

    print("Embedding and storing chunks (first run downloads the model, be patient)...")
    store = VectorStore(persist_dir="./test_chroma_db")
    store.add_chunks(chunks, source_name=file_path)
    print(f"Stored. Collection now has {store.count()} chunks total.")

    print("\nType a question about your document. Type 'quit' to exit.")
    print("Look at the retrieved chunks: are they actually relevant to your question?\n")

    while True:
        query = input("Question: ").strip()
        if query.lower() in ("quit", "exit"):
            break
        if not query:
            continue

        results = store.query(query, top_k=3)

        print(f"\n--- Top {len(results)} retrieved chunks ---")
        for i, r in enumerate(results):
            print(f"\n[{i}] distance={r['distance']:.4f} source={r['source']}")
            print(r["text"][:300] + ("..." if len(r["text"]) > 300 else ""))
        print()


if __name__ == "__main__":
    main()
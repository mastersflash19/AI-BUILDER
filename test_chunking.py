"""
test_chunking.py

RUN THIS FIRST. Before you write a single line of embedding or vector DB
code, look at your chunks with your own eyes.

Usage:
    py test_chunking.py path/to/your_document.txt

What to look for:
- Does chunk_fixed_size cut words or sentences in half? (It will. That's the point.)
- Does chunk_by_paragraph produce chunks that read naturally?
- Does chunk_by_sentence keep related ideas together, or fragment them?
- Are any chunks suspiciously tiny (a single leftover sentence) or huge?

There's no "correct" answer printed here — this is a manual inspection
step, not a unit test. You're building intuition for chunk quality.
"""

import sys
from chunking import chunk_fixed_size, chunk_by_paragraph, chunk_by_sentence


def print_chunks(label: str, chunks: list[str]):
    print(f"\n{'=' * 60}")
    print(f"{label} — {len(chunks)} chunks")
    print("=" * 60)
    for i, chunk in enumerate(chunks):
        print(f"\n--- Chunk {i} ({len(chunk)} chars) ---")
        print(chunk)


def main():
    if len(sys.argv) < 2:
        print("Usage: py test_chunking.py path/to/document.txt")
        print("(No file given — using a short built-in sample instead.)")
        text = SAMPLE_TEXT
    else:
        with open(sys.argv[1], "r", encoding="utf-8") as f:
            text = f.read()

    print_chunks("FIXED SIZE (naive)", chunk_fixed_size(text, chunk_size=300, overlap=30))
    print_chunks("BY PARAGRAPH", chunk_by_paragraph(text, max_chunk_size=300))
    print_chunks("BY SENTENCE", chunk_by_sentence(text, max_chunk_size=300))


SAMPLE_TEXT = """Retrieval-Augmented Generation, or RAG, is a technique that combines
information retrieval with text generation. Instead of relying only on
what a language model learned during training, RAG systems fetch
relevant documents at query time and feed them into the model's context.

This matters because language models have a knowledge cutoff and can
hallucinate facts. By grounding responses in retrieved documents, RAG
systems can answer questions about recent events or private data the
model was never trained on.

The quality of a RAG system depends heavily on three things: how
documents are chunked, how well the embedding model captures semantic
meaning, and how the retrieved chunks are used in the final prompt. Get
any of these wrong and the system will confidently produce wrong answers.
"""


if __name__ == "__main__":
    main()
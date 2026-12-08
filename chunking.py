"""
chunking.py

STAGE 1 of the RAG pipeline: splitting documents into chunks.

WHY THIS MATTERS (read this before you touch embeddings or vector DBs):
Bad chunking is the #1 silent failure mode in RAG systems. If a chunk cuts
a sentence in half, or splits a table's header from its rows, retrieval
can find the "right" chunk and still give the LLM garbage to work with.

You should run test_chunking.py and actually READ the printed chunks
before moving to vector_store.py. Don't skip this.
"""

import re


def chunk_fixed_size(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Naive chunking: just slice the text every `chunk_size` characters,
    with a bit of `overlap` so we don't lose context at chunk boundaries.

    This is the simplest possible strategy. It WILL cut sentences and
    words in half. We start here so you can see that problem with your
    own eyes, not just take my word for it.
    """
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        # move start forward by chunk_size, but step back by `overlap`
        # so consecutive chunks share a bit of context
        start += chunk_size - overlap

    return [c for c in chunks if c]  # drop empty chunks


def chunk_by_paragraph(text: str, max_chunk_size: int = 500, heading_max_length: int = 60) -> list[str]:
    """
    Smarter chunking: split on paragraph boundaries (double newlines) first,
    then merge small paragraphs together until we approach max_chunk_size.

    This respects natural document structure instead of blindly counting
    characters. Compare the output of this against chunk_fixed_size on the
    same document — the difference is the whole lesson.

    HEADING FIX: short paragraphs that look like headings (short, and not
    ending in sentence punctuation) get force-merged with whatever comes
    next, even if that pushes past max_chunk_size. A heading with no
    content attached is useless for retrieval — better to slightly break
    the size limit than to store a chunk that's just a title.
    """
    # split on one or more blank lines
    paragraphs = re.split(r"\n\s*\n", text)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]

    chunks = []
    current_chunk = ""
    # tracks whether `current_chunk` is currently JUST a heading-like
    # paragraph, waiting to be merged with real content
    current_is_heading = False

    def looks_like_heading(para: str) -> bool:
        return len(para) <= heading_max_length and not para.rstrip().endswith((".", "!", "?"))

    for para in paragraphs:
        if not current_chunk:
            # nothing accumulated yet — start fresh with this paragraph
            current_chunk = para
            current_is_heading = looks_like_heading(para)
            continue

        if current_is_heading:
            # current_chunk is a lonely heading — force-attach this
            # paragraph to it regardless of size, then it's no longer
            # heading-only
            current_chunk = f"{current_chunk}\n\n{para}"
            current_is_heading = False
            continue

        # normal case: flush if adding this paragraph would blow past
        # our size limit, otherwise keep accumulating
        if len(current_chunk) + len(para) > max_chunk_size:
            chunks.append(current_chunk.strip())
            current_chunk = para
            current_is_heading = looks_like_heading(para)
        else:
            current_chunk = f"{current_chunk}\n\n{para}"

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks


def chunk_by_sentence(text: str, max_chunk_size: int = 500) -> list[str]:
    """
    Even smarter: split on sentence boundaries so we never cut a
    sentence in half, then group sentences together up to max_chunk_size.

    Uses a simple regex for sentence splitting. It's not perfect
    (abbreviations like "Dr." will trip it up) but it's good enough to
    learn the concept. Production systems often use a proper sentence
    tokenizer (e.g. nltk or spacy) for this.
    """
    # split on '.', '!', or '?' followed by a space and a capital letter
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    current_chunk = ""

    for sentence in sentences:
        if current_chunk and len(current_chunk) + len(sentence) > max_chunk_size:
            chunks.append(current_chunk.strip())
            current_chunk = sentence
        else:
            current_chunk = f"{current_chunk} {sentence}" if current_chunk else sentence

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks
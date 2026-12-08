"""
vector_store.py

STAGE 2 of the RAG pipeline: turning chunks into embeddings and storing
them so we can search by MEANING, not just keyword matching.

We use:
- sentence-transformers for embeddings (runs locally, free, no API calls)
- ChromaDB as the vector store (embedded, no server to set up)
"""

import chromadb
from sentence_transformers import SentenceTransformer

# It turns text into 384-dimensional vectors.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


class VectorStore:
    def __init__(self, collection_name: str = "documents", persist_dir: str = "./chroma_db"):
        # Loading the embedding model. First run will download it — that's normal.
        self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)

        # PersistentClient saves the DB to disk so you don't re-embed
        # everything every time you restart the app.
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_chunks(self, chunks: list[str], source_name: str = "document"):
        """
        Embed a list of text chunks and store them with metadata.

        We store `source_name` as metadata so that later, when we
        retrieve a chunk, we know which document it came from — useful
        for citing sources in the final answer.
        """
        if not chunks:
            return

        # encode() runs the chunks through the embedding model.
        # This is the step that turns text into numbers.
        embeddings = self.embedder.encode(chunks).tolist()

        # Chroma needs a unique string ID per item. We build simple ones
        # from the source name + index.
        ids = [f"{source_name}_{i}" for i in range(len(chunks))]
        metadatas = [{"source": source_name, "chunk_index": i} for i in range(len(chunks))]

        self.collection.add(
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
            ids=ids,
        )

    def query(self, query_text: str, top_k: int = 3) -> list[dict]:
        """
        Embed the query and find the top_k most similar chunks.

        Returns a list of dicts: {"text": ..., "source": ..., "distance": ...}
        Lower distance = more similar (Chroma's default is a distance metric,
        not a similarity score, so smaller numbers are better here).
        """
        query_embedding = self.embedder.encode([query_text]).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
        )

        # Chroma returns parallel lists; zip them into a friendlier structure.
        output = []
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for doc, meta, dist in zip(documents, metadatas, distances):
            output.append({
                "text": doc,
                "source": meta.get("source", "unknown"),
                "distance": dist,
            })

        return output

    def count(self) -> int:
        """Useful sanity check: how many chunks are actually stored?"""
        return self.collection.count()
"""
Embedding-based document retriever using Vertex AI text embeddings.
Supports in-memory FAISS index for fast sub-200ms p95 retrieval.
"""

import os
import json
import hashlib
from pathlib import Path
from typing import Optional

import numpy as np
from google.cloud import aiplatform
import vertexai
from vertexai.language_models import TextEmbeddingModel

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

from .logger import get_logger

logger = get_logger(__name__)


class DocumentRetriever:
    """
    Embedding-based retriever over a corpus of chunked documents.
    Uses Vertex AI text-embedding-004 and FAISS for ANN search.
    Falls back to cosine similarity for small corpora.
    """

    EMBEDDING_MODEL = "text-embedding-004"
    EMBED_DIM = 768
    CHUNK_SIZE = 512       # tokens
    CHUNK_OVERLAP = 64

    def __init__(
        self,
        corpus_path: Optional[str] = None,
        index_path: Optional[str] = None,
    ):
        self.embedding_model = TextEmbeddingModel.from_pretrained(self.EMBEDDING_MODEL)
        self.chunks: list[dict] = []
        self.embeddings: Optional[np.ndarray] = None
        self.index = None

        if corpus_path:
            self.load_corpus(corpus_path, index_path)

    # ------------------------------------------------------------------ #
    # Corpus loading
    # ------------------------------------------------------------------ #

    def load_corpus(self, corpus_path: str, index_path: Optional[str] = None):
        """Load and index documents from a directory of .txt or .pdf files."""
        corpus_path = Path(corpus_path)
        raw_docs = self._load_documents(corpus_path)
        self.chunks = self._chunk_documents(raw_docs)
        logger.info(f"Loaded {len(self.chunks)} chunks from {len(raw_docs)} documents.")

        if index_path and Path(index_path).exists():
            self._load_index(index_path)
        else:
            self._build_index(index_path)

    def _load_documents(self, path: Path) -> list[dict]:
        docs = []
        for fp in path.glob("**/*"):
            if fp.suffix not in {".txt", ".md"}:
                continue
            text = fp.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                docs.append({"source": str(fp), "text": text})
        return docs

    def _chunk_documents(self, docs: list[dict]) -> list[dict]:
        chunks = []
        for doc in docs:
            words = doc["text"].split()
            step = self.CHUNK_SIZE - self.CHUNK_OVERLAP
            for i in range(0, max(1, len(words) - self.CHUNK_OVERLAP), step):
                chunk_text = " ".join(words[i : i + self.CHUNK_SIZE])
                chunk_id = hashlib.md5(
                    f"{doc['source']}:{i}".encode()
                ).hexdigest()[:12]
                chunks.append(
                    {"id": chunk_id, "source": doc["source"], "text": chunk_text}
                )
        return chunks

    # ------------------------------------------------------------------ #
    # Index build / load
    # ------------------------------------------------------------------ #

    def _build_index(self, save_path: Optional[str] = None):
        logger.info("Building embedding index...")
        texts = [c["text"] for c in self.chunks]
        embeddings = self._embed_batch(texts)
        self.embeddings = np.array(embeddings, dtype=np.float32)

        if FAISS_AVAILABLE and len(self.chunks) > 100:
            self.index = faiss.IndexFlatIP(self.EMBED_DIM)
            faiss.normalize_L2(self.embeddings)
            self.index.add(self.embeddings)
            logger.info(f"FAISS index built with {self.index.ntotal} vectors.")
        else:
            logger.info("Using cosine similarity (corpus < 100 chunks or FAISS unavailable).")

        if save_path:
            self._save_index(save_path)

    def _save_index(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.save(f"{path}.npy", self.embeddings)
        with open(f"{path}.meta.json", "w") as f:
            json.dump(self.chunks, f)
        logger.info(f"Index saved to {path}")

    def _load_index(self, path: str):
        self.embeddings = np.load(f"{path}.npy")
        with open(f"{path}.meta.json") as f:
            self.chunks = json.load(f)
        if FAISS_AVAILABLE:
            self.index = faiss.IndexFlatIP(self.EMBED_DIM)
            self.index.add(self.embeddings)
        logger.info(f"Index loaded: {len(self.chunks)} chunks.")

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """Return top-k most relevant chunks for a query."""
        if not self.chunks:
            return []

        q_emb = np.array(self._embed_batch([query]), dtype=np.float32)

        if self.index is not None:
            faiss.normalize_L2(q_emb)
            scores, indices = self.index.search(q_emb, top_k)
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self.chunks):
                    results.append({**self.chunks[idx], "score": float(score)})
        else:
            # Cosine similarity fallback
            norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
            normed = self.embeddings / (norms + 1e-10)
            q_norm = q_emb / (np.linalg.norm(q_emb) + 1e-10)
            scores = (normed @ q_norm.T).flatten()
            top_indices = np.argsort(scores)[::-1][:top_k]
            results = [
                {**self.chunks[i], "score": float(scores[i])} for i in top_indices
            ]

        return results

    def _embed_batch(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            responses = self.embedding_model.get_embeddings(batch)
            all_embeddings.extend([r.values for r in responses])
        return all_embeddings

    def add_documents(self, docs: list[dict]):
        """Incrementally add documents to the index."""
        new_chunks = self._chunk_documents(docs)
        if not new_chunks:
            return
        new_embs = np.array(
            self._embed_batch([c["text"] for c in new_chunks]), dtype=np.float32
        )
        self.chunks.extend(new_chunks)
        self.embeddings = (
            np.vstack([self.embeddings, new_embs])
            if self.embeddings is not None
            else new_embs
        )
        if self.index is not None:
            if FAISS_AVAILABLE:
                faiss.normalize_L2(new_embs)
                self.index.add(new_embs)
        logger.info(f"Added {len(new_chunks)} chunks. Total: {len(self.chunks)}")

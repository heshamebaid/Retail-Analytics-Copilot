"""Document retrieval module using TF-IDF vectorization.

This module provides paragraph-level chunking and retrieval of markdown documents
using TF-IDF vectorization and cosine similarity.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class DocChunk:
    """A single retrievable text chunk with metadata and relevance score."""

    chunk_id: str
    source: str
    content: str
    score: float
    metadata: Dict[str, str]

    def to_dict(self) -> Dict[str, str]:
        """Convert chunk to dictionary format for state serialization."""
        payload = asdict(self)
        payload["score"] = float(round(self.score, 6))
        return payload


class DocumentRetriever:
    """TF-IDF based document retriever for local markdown files.
    
    Chunks documents at paragraph level and uses TF-IDF vectorization
    with cosine similarity for retrieval.
    """

    def __init__(
        self,
        docs_path: str | Path,
        chunk_lines: int = 6,
        chunk_overlap: int = 1,
        min_token_len: int = 12,
    ) -> None:
        """Initialize document retriever.
        
        Args:
            docs_path: Directory containing markdown files.
            chunk_lines: Unused (kept for compatibility).
            chunk_overlap: Unused (kept for compatibility).
            min_token_len: Minimum character length for a valid chunk.
        """
        self.docs_path = Path(docs_path)
        self.chunk_lines = chunk_lines
        self.chunk_overlap = chunk_overlap
        self.min_token_len = min_token_len

        if not self.docs_path.exists():
            raise FileNotFoundError(f"Docs path not found: {self.docs_path}")

        self._chunks: List[DocChunk] = []
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = None
        self._build_index()

    def _build_index(self) -> None:
        """Build TF-IDF index from all markdown files in docs directory."""
        texts: List[str] = []
        for doc_file in sorted(self.docs_path.glob("*.md")):
            texts.extend(self._chunk_file(doc_file))

        if not texts:
            self._matrix = np.zeros((0, 0))
            return

        joined_chunks = [chunk.content for chunk in self._chunks]
        self._matrix = self._vectorizer.fit_transform(joined_chunks)

    def _chunk_file(self, path: Path) -> Sequence[str]:
        """Chunk a markdown file into paragraphs.
        
        Args:
            path: Path to markdown file.
        
        Returns:
            List of paragraph text strings.
        """
        raw_text = path.read_text(encoding="utf-8")
        paragraphs = [p.strip() for p in raw_text.split("\n\n") if p.strip()]
        
        chunks: List[str] = []
        for para in paragraphs:
            if len(para) < self.min_token_len:
                continue
            chunk_id = f"{path.stem}::chunk{len(self._chunks)}"
            chunk = DocChunk(
                chunk_id=chunk_id,
                source=path.name,
                content=para,
                score=0.0,
                metadata={"filename": path.name},
            )
            self._chunks.append(chunk)
            chunks.append(para)
        return chunks

    def retrieve(self, query: str, k: int = 4) -> List[DocChunk]:
        """Retrieve top-k most relevant document chunks for a query.
        
        Args:
            query: Search query string.
            k: Number of top results to return.
        
        Returns:
            List of DocChunk objects sorted by relevance score (descending).
        """
        if self._matrix is None or self._matrix.shape[0] == 0:
            return []

        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix).flatten()
        top_idx = np.argsort(scores)[::-1][:k]

        results: List[DocChunk] = []
        for idx in top_idx:
            chunk = self._chunks[int(idx)]
            score = float(scores[int(idx)])
            results.append(
                DocChunk(
                    chunk_id=chunk.chunk_id,
                    source=chunk.source,
                    content=chunk.content,
                    score=score,
                    metadata=chunk.metadata,
                )
            )
        return results

    def as_state(self, query: str, k: int = 4) -> List[Dict[str, str]]:
        """Retrieve chunks and convert to dictionary format for agent state."""
        return [chunk.to_dict() for chunk in self.retrieve(query, k=k)]

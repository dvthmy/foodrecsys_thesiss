"""Ingredient embedding service using EmbeddingGemma via Ollama.

This service mirrors the public API of `IngredientEmbedder` but uses
Ollama's `/api/embeddings` endpoint with a local GGUF model instead of
SentenceTransformers.

Design:
- EmbeddingGemma GGUF is downloaded via `download_embeddinggemma_gguf.py`
- The GGUF is imported into Ollama as a model, e.g. `embeddinggemma-300M-BF16`
- This service sends text to Ollama and receives embedding vectors
"""

from __future__ import annotations

import logging
import threading
from typing import Literal

import numpy as np
import requests

logger = logging.getLogger(__name__)


class IngredientEmbedderOllama:
    """Service for generating ingredient embeddings using EmbeddingGemma via Ollama.

    The goal is to keep the same logical behavior as `IngredientEmbedder`
    but delegate the actual embedding computation to an Ollama model that
    wraps a local EmbeddingGemma GGUF file.
    """

    # Name of the model in Ollama (created from the GGUF file)
    DEFAULT_MODEL = "embeddinggemma-300M-BF16"

    # Output dimension we keep (Embeddings are typically 768; we truncate to 512)
    OUTPUT_DIM = 512

    # Asymmetric retrieval prefixes (same semantics as SentenceTransformers version)
    QUERY_PREFIX = "task: search result | query: {text}"
    DOCUMENT_PREFIX = "title: {title} | text: {text}"
    DOC_TEMPLATE = "title: {title} | text: {text}"

    def __init__(
        self,
        model_name: str | None = None,
        base_url: str = "http://localhost:11434",
        output_dim: int | None = None,
    ):
        """Initialize the Ollama-based ingredient embedder.

        Args:
            model_name: Ollama model name. Defaults to EmbeddingGemma 300M GGUF.
            base_url: URL where Ollama server is running.
            output_dim: Output embedding dimension. Defaults to 512 (truncated).
        """
        self._model_name = model_name or self.DEFAULT_MODEL
        self._base_url = base_url.rstrip("/")
        self._output_dim = output_dim or self.OUTPUT_DIM

        logger.info(
            "Initializing IngredientEmbedderOllama with model=%s, base_url=%s, output_dim=%s",
            self._model_name,
            self._base_url,
            self._output_dim,
        )

    @property
    def embedding_dim(self) -> int:
        """Get the dimension of the output embedding vectors."""
        return self._output_dim

    def _prepare_query_text(self, query: str) -> str:
        """Prepare query text for asymmetric retrieval (query side)."""
        return self.QUERY_PREFIX.format(text=query.lower().strip())

    def _prepare_document_text(
        self,
        ingredient: str,
        description: str | None = None,
        dish_name: str | None = None,
    ) -> str:
        """Prepare document text for asymmetric retrieval (document side)."""
        title = ingredient.lower().strip()

        if description:
            text = description.lower().strip()
        elif dish_name:
            text = f"food ingredient used in {dish_name.lower().strip()}"
        else:
            text = "food ingredient"

        return self.DOCUMENT_PREFIX.format(title=title, text=text)

    def _ollama_embed(self, text: str) -> np.ndarray:
        """Call Ollama's embeddings API and return a numpy vector.

        Args:
            text: Input text to embed.

        Returns:
            Numpy 1D array with embedding values (possibly truncated).
        """
        url = f"{self._base_url}/api/embeddings"
        payload = {
            "model": self._model_name,
            "prompt": text,
        }

        logger.debug("Requesting embeddings from Ollama model=%s", self._model_name)

        try:
            response = requests.post(url, json=payload, timeout=60)
            response.raise_for_status()
        except requests.RequestException as exc:  # noqa: B904
            logger.error("Failed to call Ollama embeddings API: %s", exc)
            raise ConnectionError(
                f"Failed to connect to Ollama at {self._base_url}: {exc}"
            ) from exc

        data = response.json()
        embedding = data.get("embedding")

        if not isinstance(embedding, list):
            logger.error("Invalid embedding response from Ollama: %s", data)
            raise ValueError("Invalid embedding response from Ollama (missing 'embedding')")

        vec = np.asarray(embedding, dtype=float)
        if vec.ndim != 1:
            logger.error("Expected 1D embedding vector, got shape %s", vec.shape)
            raise ValueError(f"Expected 1D embedding vector, got shape {vec.shape}")

        if self._output_dim and vec.shape[0] > self._output_dim:
            vec = vec[: self._output_dim]

        # Normalize to unit vector (cosine similarity friendly)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm

        return vec

    def embed_ingredient(
        self,
        ingredient: str,
        mode: Literal["query", "document"] = "document",
        dish_name: str | None = None,
        description: str | None = "food ingredient",
    ) -> list[float]:
        """Generate embedding for an ingredient using Ollama EmbeddingGemma.

        Args:
            ingredient: Ingredient name.
            mode: "query" or "document", following EmbeddingGemma asymmetry.
            dish_name: Optional dish name for context.
            description: Optional description or context.

        Returns:
            List of floats representing the embedding vector.
        """
        if mode == "query":
            # For queries, we pass raw text (model may handle prefixes internally).
            text = ingredient.lower().strip()
        else:
            # For documents, build a title/text format similar to the HF version.
            if description:
                content = description.lower().strip()
            else:
                content = "food ingredient"

            text = self.DOC_TEMPLATE.format(
                title=ingredient.lower().strip(),
                text=content,
            )

        vec = self._ollama_embed(text)
        return vec.tolist()

    def compute_similarity(
        self,
        embedding1: list[float],
        embedding2: list[float],
    ) -> float:
        """Compute cosine similarity between two embeddings."""
        e1 = np.array(embedding1, dtype=float)
        e2 = np.array(embedding2, dtype=float)

        # Avoid division by zero
        if e1.ndim != 1 or e2.ndim != 1 or e1.size == 0 or e2.size == 0:
            return 0.0

        denom = float(np.linalg.norm(e1) * np.linalg.norm(e2))
        if denom == 0.0:
            return 0.0

        return float(np.dot(e1, e2) / denom)

    def find_similar(
        self,
        query_ingredient: str,
        candidate_embeddings: list[list[float]],
        candidate_names: list[str],
        top_k: int = 5,
        threshold: float = 0.0,
    ) -> list[dict]:
        """Find similar ingredients from a list of candidates.

        Args:
            query_ingredient: Ingredient to search for.
            candidate_embeddings: Pre-computed embeddings of candidates.
            candidate_names: Names corresponding to the embeddings.
            top_k: Number of top results to return.
            threshold: Minimum similarity score to include.

        Returns:
            List of dicts with 'name' and 'score' keys, sorted by score descending.
        """
        if not candidate_embeddings:
            return []

        query_vec = np.array(
            self.embed_ingredient(query_ingredient, mode="query"),
            dtype=float,
        )
        candidates = np.array(candidate_embeddings, dtype=float)

        # Compute cosine similarity assuming vectors are roughly normalized
        dots = candidates @ query_vec
        norms = np.linalg.norm(candidates, axis=1) * np.linalg.norm(query_vec)
        # Avoid division by zero
        with np.errstate(divide="ignore", invalid="ignore"):
            similarities = np.where(norms > 0, dots / norms, 0.0)

        indices = np.argsort(similarities)[::-1]

        results: list[dict] = []
        for idx in indices[:top_k]:
            score = float(similarities[idx])
            if score >= threshold:
                results.append(
                    {
                        "name": candidate_names[idx],
                        "score": score,
                    }
                )

        return results

    def embed_with_category_context(
        self,
        ingredient: str,
        category: str | None = None,
        origin: str | None = None,
    ) -> list[float]:
        """Generate embedding with additional category/origin context.

        This mirrors the behavior of the SentenceTransformers-based version by
        building a richer description and embedding it as a document.
        """
        context_parts: list[str] = []
        if category:
            context_parts.append(category)
        if origin:
            context_parts.append(f"{origin} cuisine")
        context_parts.append("food ingredient")

        description = " ".join(context_parts)
        text = self._prepare_document_text(
            ingredient=ingredient,
            description=description,
        )

        vec = self._ollama_embed(text)
        return vec.tolist()


_embedder_ollama: IngredientEmbedderOllama | None = None
_embedder_ollama_lock = threading.Lock()


def get_ingredient_embedder_ollama(
    model_name: str | None = None,
    base_url: str = "http://localhost:11434",
) -> IngredientEmbedderOllama:
    """Get or create the global IngredientEmbedderOllama instance."""
    global _embedder_ollama
    with _embedder_ollama_lock:
        if _embedder_ollama is None:
            _embedder_ollama = IngredientEmbedderOllama(
                model_name=model_name,
                base_url=base_url,
            )
        return _embedder_ollama


"""Services package for external integrations."""

from src.config import config
from src.services.neo4j_service import Neo4jService
from src.services.clip_embedder import CLIPEmbedder, get_clip_embedder
from src.services.gemma_extractor import GemmaExtractor, get_gemma_extractor
from src.services.ingredient_embedder import IngredientEmbedder, get_ingredient_embedder
from src.services.ingredient_canonicalizer import IngredientCanonicalizer, get_canonicalizer
from src.services.gemma_extractor_ollama import (
    GemmaExtractorOllama,
    OllamaUnavailableError as ExtractorOllamaUnavailableError,
    get_gemma_extractor_ollama,
)


def get_ingredient_embedder_with_fallback() -> IngredientEmbedder:
    """Get ingredient embedder using Transformers/SentenceTransformers only.

    Returns:
        IngredientEmbedder instance (Transformers-based).
    """
    return get_ingredient_embedder()


def get_gemma_extractor_with_fallback(
    preload: bool = True,
) -> GemmaExtractor | GemmaExtractorOllama:
    """Get Gemma extractor, preferring Ollama with fallback to Transformers.

    Behavior:
    - If USE_OLLAMA_EXTRACTION is false: always use local Transformers GemmaExtractor.
    - If true: try GemmaExtractorOllama first; on any OllamaUnavailableError, fall back.
    """
    if not config.USE_OLLAMA_EXTRACTION:
        return get_gemma_extractor(preload=preload)

    try:
        extractor = get_gemma_extractor_ollama(preload=preload)
        return extractor
    except ExtractorOllamaUnavailableError as exc:
        import logging

        logger = logging.getLogger(__name__)
        logger.warning(
            "Ollama Gemma extractor unavailable, falling back to local Transformers: %s",
            exc,
        )
        return get_gemma_extractor(preload=preload)


__all__ = [
    "Neo4jService",
    "GemmaExtractor",
    "get_gemma_extractor",
    "GemmaExtractorOllama",
    "get_gemma_extractor_ollama",
    "get_gemma_extractor_with_fallback",
    "CLIPEmbedder",
    "get_clip_embedder",
    "IngredientEmbedder",
    "get_ingredient_embedder",
    "get_ingredient_embedder_with_fallback",
    "IngredientCanonicalizer",
    "get_canonicalizer",
]

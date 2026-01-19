"""CLIP service for generating image embeddings.

Uses OpenAI's CLIP model via Hugging Face Transformers to generate
embeddings for dish images, enabling visual similarity search.
"""

import logging
import threading
from pathlib import Path
from typing import Any
from io import BytesIO

import torch
import requests
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# No HuggingFace login needed - using local model files

logger = logging.getLogger(__name__)

class CLIPEmbedder:
    """Service for generating image embeddings using CLIP."""

    # Local model path (relative to project root)
    DEFAULT_MODEL = "./models/clip-vit-b32"

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
    ):
        """Initialize the CLIP embedder.

        Args:
            model_name: Hugging Face model name. Defaults to ViT-B/32.
            device: Device to run on ('cpu', 'cuda', 'mps'). Auto-detected if None.
        """
        self._model_name = model_name or self.DEFAULT_MODEL
        self._device = device or self._detect_device()
        self._model: CLIPModel | None = None
        self._processor: CLIPProcessor | None = None
        self._lock = threading.Lock()

    def _detect_device(self) -> str:
        """Detect the best available device.

        Returns:
            Device string ('cuda', 'mps', or 'cpu').
        """
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _load_model(self) -> None:
        """Load the CLIP model and processor from local files (lazy loading)."""
        if self._model is None:
            with self._lock:
                # Double-check after acquiring lock
                if self._model is None:
                    logger.info("Loading CLIP model from local path: %s", self._model_name)
                    self._processor = CLIPProcessor.from_pretrained(
                        self._model_name,
                        local_files_only=True,
                    )
                    self._model = CLIPModel.from_pretrained(
                        self._model_name,
                        local_files_only=True,
                    )
                    self._model.to(self._device)
                    self._model.eval()
                    logger.info("CLIP model loaded on device: %s", self._device)

    @property
    def model(self) -> CLIPModel:
        """Get the CLIP model (loads if not already loaded)."""
        self._load_model()
        return self._model

    @property
    def processor(self) -> CLIPProcessor:
        """Get the CLIP processor (loads if not already loaded)."""
        self._load_model()
        return self._processor

    @property
    def embedding_dim(self) -> int:
        """Get the dimension of the embedding vectors.

        Returns:
            Embedding dimension (512 for ViT-B/32).
        """
        return self.model.config.projection_dim

    def embed_image(self, image_path: str | Path) -> list[float]:
        """Generate embedding for a single image.

        Args:
            image_path: Path to the image file OR URL to an image.

        Returns:
            List of floats representing the image embedding.

        Raises:
            FileNotFoundError: If image file doesn't exist.
            ValueError: If image cannot be processed.
        """
        image_path_str = str(image_path)
        is_url = image_path_str.startswith(("http://", "https://"))

        # Load image either from local path or URL
        if is_url:
            try:
                response = requests.get(image_path_str, timeout=30, stream=True)
                response.raise_for_status()
                image = Image.open(response.raw).convert("RGB")
            except Exception as e:
                raise ValueError(f"Failed to download image from URL {image_path_str}: {e}")
        else:
            image_path_obj = Path(image_path)
            if not image_path_obj.exists():
                raise FileNotFoundError(f"Image not found: {image_path_obj}")
            try:
                image = Image.open(image_path_obj).convert("RGB")
            except Exception as e:
                raise ValueError(f"Failed to open image file {image_path_obj}: {e}")

        try:
            # Preprocess image
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

            # Generate embedding
            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)

                # Normalize the embedding
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            # Convert to list of floats
            return image_features.squeeze().cpu().tolist()

        except Exception as e:
            raise ValueError(f"Failed to process image {image_path}: {e}")




    def compute_similarity(
        self,
        embedding1: list[float],
        embedding2: list[float],
    ) -> float:
        """Compute cosine similarity between two embeddings.

        Args:
            embedding1: First embedding vector.
            embedding2: Second embedding vector.

        Returns:
            Cosine similarity score (-1 to 1).
        """
        t1 = torch.tensor(embedding1)
        t2 = torch.tensor(embedding2)
        return torch.nn.functional.cosine_similarity(t1, t2, dim=0).item()


# Global embedder instance (lazy loaded)
_embedder: CLIPEmbedder | None = None
_embedder_lock = threading.Lock()


def get_clip_embedder() -> CLIPEmbedder:
    """Get or create the global CLIP embedder instance.

    Returns:
        CLIPEmbedder singleton instance.
    """
    global _embedder
    with _embedder_lock:
        if _embedder is None:
            _embedder = CLIPEmbedder()
        return _embedder

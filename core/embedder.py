"""
embedder.py
Wraps open-source CLIP models (via sentence-transformers) to turn images
into vectors ("embeddings") that can be compared for visual similarity.

Multiple model choices are supported (see AVAILABLE_MODELS below), trading
off speed vs. accuracy. All run comfortably offline on CPU or Apple
Silicon's MPS backend. Each model's weights are downloaded once (cached
locally by huggingface_hub) and then work with no internet connection.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

# Model choices, all CLIP variants supported directly by sentence-transformers.
# Dimension = length of the output vector. Larger models are slower but
# generally produce more accurate similarity rankings.
AVAILABLE_MODELS: Dict[str, dict] = {
    "clip-ViT-B-32": {
        "label": "CLIP ViT-B/32 (fast, default)",
        "description": "Smallest and fastest. Great default for dozens–hundreds of images.",
        "dimension": 512,
    },
    "clip-ViT-B-16": {
        "label": "CLIP ViT-B/16 (balanced)",
        "description": "Slower than B/32, generally more accurate matches.",
        "dimension": 512,
    },
    "clip-ViT-L-14": {
        "label": "CLIP ViT-L/14 (most accurate, slowest)",
        "description": "Largest model. Best accuracy, noticeably slower on CPU.",
        "dimension": 768,
    },
}

DEFAULT_MODEL_NAME = "clip-ViT-B-32"

# Process-local cache of loaded models, keyed by model name, so switching
# models doesn't reload one already in memory, and so Streamlit reruns don't
# reload the same model repeatedly.
_loaded_models: Dict[str, SentenceTransformer] = {}


def _pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_model(model_name: str = DEFAULT_MODEL_NAME) -> SentenceTransformer:
    """
    Load (and cache) a CLIP model by name. Cached in-process per model name,
    so switching between models keeps previously-loaded ones warm instead of
    reloading from disk each time.
    """
    if model_name not in AVAILABLE_MODELS:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {list(AVAILABLE_MODELS)}"
        )
    if model_name not in _loaded_models:
        device = _pick_device()
        _loaded_models[model_name] = SentenceTransformer(model_name, device=device)
    return _loaded_models[model_name]


def embed_images(
    image_paths: List[str],
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 16,
) -> np.ndarray:
    """
    Embed a list of image file paths into L2-normalized vectors using the
    given model.

    Returns:
        np.ndarray of shape (N, D), L2-normalized (so dot product ==
        cosine similarity).
    """
    model = get_model(model_name)
    images = [Image.open(p).convert("RGB") for p in image_paths]
    embeddings = model.encode(
        images,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embeddings.astype(np.float32)


def embed_single_image(image_path: str, model_name: str = DEFAULT_MODEL_NAME) -> np.ndarray:
    """Embed a single image (e.g. the user's query image). Returns shape (D,)."""
    return embed_images([image_path], model_name=model_name)[0]

import torch
from sentence_transformers import SentenceTransformer
from typing import List, Optional
import numpy as np
from .config import ModelConfig

class EmbeddingLoader:
    """
    Singleton class to load and manage the SentenceTransformer model.
    Ensures the model is loaded only once and placed on the correct device.
    """
    _instance: Optional['EmbeddingLoader'] = None
    _model: Optional[SentenceTransformer] = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(EmbeddingLoader, cls).__new__(cls)
        return cls._instance

    def __init__(self, config: Optional[ModelConfig] = None):
        # Only initialize if the model hasn't been loaded yet
        if self._model is not None:
            return
            
        if config is None:
            config = ModelConfig()
            
        model_name = 'sentence-transformers/all-MiniLM-L6-v2'
        print(f"Loading embedding model: {model_name}...")
        
        # Load the model directly onto the target device (CUDA or CPU)
        self._model = SentenceTransformer(model_name, device=config.device)
        print(f"Model loaded on {config.device.upper()}.")

    def get_embedding(self, text: str) -> np.ndarray:
        """Returns the embedding for a single string."""
        if self._model is None:
            raise RuntimeError("EmbeddingLoader not initialized correctly.")
        return self._model.encode(text)

    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        """Returns embeddings for a list of strings."""
        if self._model is None:
            raise RuntimeError("EmbeddingLoader not initialized correctly.")
        return self._model.encode(texts)

    @property
    def embedding_dim(self) -> int:
        """Returns the dimension of the embedding vector."""
        if self._model is None:
             raise RuntimeError("EmbeddingLoader not initialized correctly.")
        return self._model.get_sentence_embedding_dimension()

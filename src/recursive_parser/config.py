from dataclasses import dataclass

@dataclass
class ModelConfig:
    """Hyperparameters for the Recursive Intent Parser."""
    embedding_dim: int = 384  # all-MiniLM-L6-v2 dimension
    hidden_dim: int = 256
    dropout: float = 0.1
    max_history_len: int = 10
    threshold: float = 0.2    # Standard confidence threshold for splits
    learning_rate: float = 8e-6
    epochs: int = 500
    batch_size: int = 32
    # Semantic guards are now handled naturally by the MLP weights. 
    # Thresholds below are kept for backwards compatibility but not used in model.py.
    cohesion_threshold: float = 1.0 
    idiom_threshold: float = 1.0
    use_amp: bool = False
    use_cache: bool = True

    @property
    def device(self) -> str:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"

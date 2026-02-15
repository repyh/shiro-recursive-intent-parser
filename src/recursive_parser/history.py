import torch
import torch.nn as nn
from .config import ModelConfig

class HistoryVector(nn.Module):
    """
    Maintains session history using a GRU cell.
    Updates the history vector based on the latest atomic intent.
    """
    def __init__(self, config: ModelConfig):
        super(HistoryVector, self).__init__()
        self.config = config
        
        # Dimensions: Input (Embedding Dim) -> Hidden (Hidden Dim)
        self.gru = nn.GRUCell(config.embedding_dim, config.hidden_dim)
        
        # Current history state
        self.register_buffer('h_t', torch.zeros(1, config.hidden_dim))

    def reset(self):
        """Resets the history (e.g., new session)."""
        self.h_t = torch.zeros(1, self.config.hidden_dim, device=self.h_t.device)

    def update(self, intent_embedding: torch.Tensor):
        """
        Updates the history vector with a new intent embedding.
        
        Args:
            intent_embedding: Tensor of shape (Batch, Embedding_Dim) or (Embedding_Dim)
        """
        if intent_embedding.dim() == 1:
            intent_embedding = intent_embedding.unsqueeze(0)
            
        # Update hidden state: h_{t} = GRU(x_t, h_{t-1})
        self.h_t = self.gru(intent_embedding, self.h_t)
        
    def get_context(self) -> torch.Tensor:
        """Returns the current history vector."""
        return self.h_t

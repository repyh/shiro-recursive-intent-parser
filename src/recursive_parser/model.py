import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import ModelConfig

class RecursiveSplitter(nn.Module):
    """
    A recursive intent parser that predicts the optimal split point
    in a sequence of word embeddings.
    """
    def __init__(self, config: ModelConfig):
        super(RecursiveSplitter, self).__init__()
        self.config = config
        
        # We add more features: [emb_L; emb_R; abs(diff); mul; context; cos_sim]
        # This explicitly highlights semantic gaps to the model
        input_dim = (config.embedding_dim * 4) + config.hidden_dim + 1
        
        self.mlp = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        self.activation = nn.Identity()

    def forward(self, embeddings: torch.Tensor, context: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        batch_size, seq_len, _ = embeddings.size()
        
        left_features = embeddings[:, :-1, :]
        right_features = embeddings[:, 1:, :]
        
        # Explicit contrastive features (Safe)
        diff = torch.abs(left_features - right_features)
        mul = left_features * right_features
        
        # Semantic Bond: Cosine Similarity (N-1 pairs)
        # Using larger epsilon for FP16 (AMP) stability
        cos_sim = F.cosine_similarity(left_features, right_features, dim=2, eps=1e-5).unsqueeze(-1)
        
        if mask is not None:
            pair_mask = mask[:, :-1] & mask[:, 1:]
            pair_mask = pair_mask.unsqueeze(-1).float()
            diff = diff * pair_mask
            mul = mul * pair_mask
            cos_sim = cos_sim * pair_mask

        context_expanded = context.unsqueeze(1).expand(-1, seq_len - 1, -1)
        
        # Combined features
        combined = torch.cat([
            left_features, 
            right_features, 
            diff, 
            mul, 
            context_expanded,
            cos_sim
        ], dim=2)
        
        scores = self.mlp(combined)
        scores = self.activation(scores).squeeze(-1)
        
        # Limit the logits range to prevent Softmax explosion
        scores = torch.clamp(scores, min=-10.0, max=10.0)
        
        if mask is not None:
            scores = scores.masked_fill(~(mask[:, :-1] & mask[:, 1:]), -10.0)
            
        # Phase 15: Ghost Logit for Atomic Training
        # We append a 0.0 score which represents "No Split".
        # If all other junction scores are < 0, the model 'picks' the ghost logit.
        ghost_logit = torch.zeros(batch_size, 1, device=scores.device)
        scores = torch.cat([scores, ghost_logit], dim=1)
            
        return scores

    def predict_split(self, embeddings: torch.Tensor, context: torch.Tensor, words: list = None, sink_bias: float = 0.0):
        """
        Finds the best split point for a single sequence.
        Returns (split_index, max_score) or (-1, score) if below threshold.
        """
        with torch.no_grad():
            # Add batch dim if needed
            if embeddings.dim() == 2:
                embeddings = embeddings.unsqueeze(0)
            if context.dim() == 1:
                context = context.unsqueeze(0)
            
            scores = self.forward(embeddings, context)
            
            # Phase 15/16: Sink Bias Tuning
            # We apply sink_bias to the Ghost Logit (last index) during inference.
            # This allows us to "lower" the barrier for splits without re-training.
            if sink_bias != 0:
                scores[:, -1] += sink_bias

            # Find max score
            max_score, max_idx = torch.max(scores, dim=1)
            
            # Convert to python scalars
            max_score = max_score.item()
            max_idx = max_idx.item()
            
            # Phase 15: Ghost Index check
            # If the max index is the Ghost Logit (last index), it's an atomic intent (-1).
            # Also check the confidence threshold.
            seq_len = embeddings.shape[1]
            if max_idx == seq_len - 1 or max_score <= self.config.threshold:
                return -1, max_score
            else:
                return max_idx, max_score  # Split AFTER this index

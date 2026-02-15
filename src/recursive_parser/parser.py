from typing import List, Union, Dict
import torch
from .embeddings import EmbeddingLoader
from .model import RecursiveSplitter
from .history import HistoryVector
from .config import ModelConfig

class IntentParser:
    def __init__(self, config: ModelConfig = None, model_path: str = "model.pt", 
                 threshold=None, cohesion_threshold=None, sink_bias=0.0):
        if config is None:
            config = ModelConfig()
        self.config = config
        self.sink_bias = sink_bias
        
        if threshold is not None:
            self.config.threshold = threshold
        if cohesion_threshold is not None:
            self.config.cohesion_threshold = cohesion_threshold
        
        # Initialize GPU-aware loader
        self.loader = EmbeddingLoader(config)
        
        # Move model to device
        self.model = RecursiveSplitter(config).to(config.device)
        self.history = HistoryVector(config).to(config.device)
        
        # Load pre-trained weights if available
        import os
        if os.path.exists(model_path):
            print(f"Loading weights from {model_path} onto {config.device.upper()}...")
            self.model.load_state_dict(torch.load(model_path, map_location=config.device))
        
        self.model.eval()  # Default to eval mode

    def reset_session(self):
        """Resets the session history."""
        self.history.reset()

    def parse(self, text: str) -> Dict:
        """
        Parses a sentence into a recursive intent tree.
        """
        # Simple whitespace tokenization for now. 
        # In production, use a proper tokenizer or the one from sentence-transformers.
        words = text.split()
        if not words:
            return {}
            
        return self._recursive_parse(words, sink_bias=self.sink_bias)

    def _recursive_parse(self, words: List[str], sink_bias: float = 0.0) -> Union[str, Dict]:
        """
        Recursively splits the list of words.
        Returns a string (if atomic) or a dictionary (if split).
        
        Side Effect: Updates self.history when an atomic intent is found.
        """
        if len(words) <= 1:
            # Atomic (single word)
            text = " ".join(words)
            self._update_history(text)
            return {
                "type": "atomic",
                "content": text
            }

        # Get embeddings for current window of words
        # Shape: (N, Embedding_Dim)
        embeddings_np = self.loader.get_embeddings(words)
        embeddings_tensor = torch.tensor(embeddings_np, dtype=torch.float32)
        
        # Get current context
        # Shape: (1, Hidden_Dim)
        context_tensor = self.history.get_context()
        
        # Move to same device as model
        device = next(self.model.parameters()).device
        embeddings_tensor = embeddings_tensor.to(device)
        context_tensor = context_tensor.to(device)

        # Predict split
        # split_idx is the index AFTER which we split.
        split_idx, score = self.model.predict_split(
            embeddings_tensor, context_tensor, words=words, sink_bias=sink_bias
        )

        if split_idx != -1:
            # We found a valid split point
            left_part = words[:split_idx+1]
            right_part = words[split_idx+1:]
            
            # Recurse Left (processed first, updates history)
            left_result = self._recursive_parse(left_part, sink_bias=sink_bias)
            
            # Recurse Right (uses updated history from Left)
            right_result = self._recursive_parse(right_part, sink_bias=sink_bias)
            
            return {
                "type": "composite",
                "split_score": score,
                "left": left_result,
                "right": right_result
            }
        else:
            # No split found above threshold -> Atomic Intent
            text = " ".join(words)
            self._update_history(text)
            
            return {
                "type": "atomic",
                "content": text
            }

    def _update_history(self, text: str):
        """Helper to embedding text and update history."""
        # Get sentence embedding for the atomic intent
        emb = self.loader.get_embedding(text)
        emb_tensor = torch.tensor(emb, dtype=torch.float32)
        device = next(self.model.parameters()).device
        emb_tensor = emb_tensor.to(device)
        
        self.history.update(emb_tensor)

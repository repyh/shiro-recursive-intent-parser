import torch
import sys
import os

# Add src to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

from recursive_parser.embeddings import EmbeddingLoader
from recursive_parser.config import ModelConfig

def diagnostic():
    config = ModelConfig()
    loader = EmbeddingLoader(config)
    
    pairs = [
        ("mac", "cheese"),
        ("salt", "pepper"),
        ("bread", "butter"),
        ("peanut", "butter"),
        ("rock", "roll"),
        ("fish", "chips"),
        ("trial", "error"),
        ("safe", "sound"),
        ("back", "forth"),
        ("turn", "on"),
        ("play", "music")
    ]
    
    print("--- Semantic Bond Diagnostic ---")
    for w1, w2 in pairs:
        emb1 = torch.tensor(loader.get_embeddings([w1]))
        emb2 = torch.tensor(loader.get_embeddings([w2]))
        
        sim = torch.nn.functional.cosine_similarity(emb1, emb2).item()
        print(f"Similarity ({w1:8} <-> {w2:8}): {sim:.4f}")

if __name__ == "__main__":
    diagnostic()

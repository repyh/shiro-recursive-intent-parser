import torch
import sys
import os

# Add src to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

from recursive_parser.parser import IntentParser
from recursive_parser.config import ModelConfig

def test_isolated():
    parser = IntentParser()
    text = "salt and pepper"
    
    print(f"--- Isolated Test: '{text}' ---")
    words = text.split()
    print(f"Tokens: {words}")
    
    embeddings = torch.tensor(parser.loader.get_embeddings(words)).to(parser.config.device)
    context = torch.zeros(1, parser.config.hidden_dim).to(parser.config.device)
    
    # We call predict_split directly
    idx, score = parser.model.predict_split(embeddings, context, words=words)
    
    print(f"Result Split Index: {idx}")
    print(f"Result Split Score: {score}")

if __name__ == "__main__":
    test_isolated()

import sys
import os
import torch

# Add src to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

from recursive_parser.parser import IntentParser

def idiom_benchmark():
    parser = IntentParser()
    
    # These were in the user_training_data.txt with -1
    test_cases = [
        "mac and cheese",
        "salt and pepper",
        "bread and butter",
        "fish and chips",
        "peanut butter and jelly",
        "rock and roll",
        "trial and error",
        "safe and sound",
        "back and forth"
    ]
    
    print("\n--- Phase 10 Idiom Benchmark ---")
    print(f"{'Idiom':<25} | {'Result':<10} | {'Score'}")
    print("-" * 50)
    
    for case in test_cases:
        # Use low-level predict_split to see the raw score
        tokens = case.split()
        embeddings = torch.tensor(parser.loader.get_embeddings(tokens)).to(parser.config.device)
        
        # We need a dummy context (zeros)
        context = torch.zeros(1, parser.config.hidden_dim).to(parser.config.device)
        
        # Predict
        idx, score = parser.model.predict_split(embeddings, context, words=tokens)
        
        status = "✅ PROTECTED" if idx == -1 else "❌ SPLIT"
        print(f"{case:<25} | {status:<10} | {score:.4f}")

if __name__ == "__main__":
    idiom_benchmark()

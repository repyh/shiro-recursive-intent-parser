from recursive_parser.train import RecursiveTrainer
from recursive_parser.config import ModelConfig
import torch

def test_training_loop():
    print("Initializing Trainer for verification...")
    config = ModelConfig(epochs=5) # Short run for verification
    trainer = RecursiveTrainer(config)
    
    # We want to check if avg_loss is a float and if it runs
    try:
        trainer.train(epochs=5)
        print("\n[SUCCESS] Training loop executed 5 epochs successfully.")
    except Exception as e:
        print(f"\n[FAILURE] Training loop failed with error: {e}")
        raise e

if __name__ == "__main__":
    test_training_loop()

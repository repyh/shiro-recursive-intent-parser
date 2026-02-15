import sys
import os

# Add src to python path so we can import recursive_parser as a top-level package
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

from recursive_parser.train import RecursiveTrainer

if __name__ == "__main__":
    print("--- Recursive Intent Parser Training Mode ---")
    trainer = RecursiveTrainer()
    trainer.train()

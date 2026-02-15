import random
import os

def split_training_data(file_path="data/final_training_data.txt", train_ratio=0.8, seed=42):
    """
    Splits the final training data into training and testing sets.
    """
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found.")
        return

    random.seed(seed)
    
    with open(file_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]

    # Shuffle for randomness
    random.shuffle(lines)
    
    split_idx = int(len(lines) * train_ratio)
    train_lines = lines[:split_idx]
    test_lines = lines[split_idx:]
    
    train_path = "data/benchmark_train.txt"
    test_path = "data/benchmark_test.txt"
    
    with open(train_path, "w", encoding="utf-8") as f:
        f.write("\n".join(train_lines) + "\n")
        
    with open(test_path, "w", encoding="utf-8") as f:
        f.write("\n".join(test_lines) + "\n")
        
    print(f"Split completed!")
    print(f"Total samples: {len(lines)}")
    print(f"Training set: {len(train_lines)} samples -> {train_path}")
    print(f"Testing set: {len(test_lines)} samples -> {test_path}")

if __name__ == "__main__":
    split_training_data()

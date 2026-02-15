def weight_data(input_file: str, adversarial_file: str, output_file: str):
    """
    Multiplies adversarial samples to ensure they outweigh common syntactic patterns.
    """
    with open(input_file, "r", encoding="utf-8") as f:
        training_lines = f.readlines()
        
    with open(adversarial_file, "r", encoding="utf-8") as f:
        adversarial_lines = f.readlines()

    final_lines = []
    
    # 1. Add normal training data (once)
    for line in training_lines:
        if line.strip() and not line.startswith("#"):
            final_lines.append(line.strip() + "\n")

    # 2. Add adversarial samples (multiplied)
    # We want these to be ~50% of the dataset
    multiplier = 20 # 60 adversarial lines * 20 = 1200 lines vs 500 normal
    
    final_lines.append("\n# --- WEIGHTED ADVERSARIAL SAMPLES ---\n")
    for _ in range(multiplier):
        for line in adversarial_lines:
            if line.strip() and not line.startswith("#") and "|" in line:
                final_lines.append(line.strip() + "\n")

    with open(output_file, "w", encoding="utf-8") as f:
        f.writelines(final_lines)

    print(f"Weighting complete. Total lines: {len(final_lines)}")

if __name__ == "__main__":
    weight_data("data/training_data_augmented.txt", "data/adversarial_data.txt", "data/final_training_data.txt")

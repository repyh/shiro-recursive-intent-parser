import os

def consolidate():
    base_dir = "data"
    source_files = [
        "training_data.txt",
        "training_data_augmented.txt",
        "adversarial_data.txt",
        "user_training_data.txt",
        "recall_reinforcement.txt",
        "power_set_data.txt"
    ]
    
    target_file = os.path.join(base_dir, "final_training_data.txt")
    
    seen = set()
    total_samples = 0
    
    with open(target_file, "w", encoding="utf-8") as outfile:
        for fname in source_files:
            fpath = os.path.join(base_dir, fname)
            if not os.path.exists(fpath):
                print(f"Warning: {fpath} not found. Skipping.")
                continue
                
            print(f"Processing {fname}...")
            with open(fpath, "r", encoding="utf-8") as infile:
                for line in infile:
                    clean_line = line.strip()
                    # Skip comments and empty lines
                    if not clean_line or clean_line.startswith("#"):
                        continue
                    
                    # Deduplicate if necessary (optional - usually better to keep duplicates for weighting)
                    # But if we want a clean set:
                    # if clean_line in seen: continue
                    # seen.add(clean_line)
                    
                    outfile.write(clean_line + "\n")
                    total_samples += 1
                    
    print(f"Consolidation complete. Total samples: {total_samples}")
    print(f"Saved to: {target_file}")

if __name__ == "__main__":
    consolidate()

import random

def augment_data(input_file: str, output_file: str):
    """
    Augments the training data to reduce syntactic bias (overfitting to 'and').
    1. Implicit Splits: Generates splits with no connecting keywords.
    2. Negative Samples: Adds 'and' as part of an atomic intent.
    """
    with open(input_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    new_lines = []
    
    # 1. Generate Implicit Splits
    # Patterns to strip
    connectors = [" and ", " then ", " then start ", " then turn ", ", then ", " while ", " as well as ", " because "]
    
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "|" not in line:
            new_lines.append(line + "\n")
            continue
            
        text, idx_str = line.split("|")
        idx = int(idx_str)
        
        # Original
        new_lines.append(f"{text}|{idx}\n")
        
        # Generate Implicit split (stripping connectors)
        if idx != -1:
            words = text.split()
            # If the word at the split point is a connector, try to remove it
            if idx < len(words) - 1:
                split_word = words[idx+1].lower()
                if any(conn.strip() == split_word for conn in connectors):
                    # Remove the connector word
                    implicit_words = words[:idx+1] + words[idx+2:]
                    implicit_text = " ".join(implicit_words)
                    # New index is still idx (index of the word BEFORE the removed split)
                    new_lines.append(f"{implicit_text}|{idx} # Implicit split\n")

    # 2. Add Mandatory Negative Samples (Syntactic Traps)
    negatives = [
        "play rock and roll|-1",
        "i want fish and chips|-1",
        "search for salt and pepper|-1",
        "stop and stare|-1",
        "up and down|-1",
        "black and white|-1",
        "buy milk and bread|-1", # Ambiguous, usually one shopping intent
        "open mac and cheese|-1",
        "turn on the television and radio|3", # Correct split for contrast
        "lock the door and window|2", # Correct split
        "it is hot here open window|3 # Hidden gap",
        "i am bored play movie|2 # Emotion gap",
        "lights on music play|1 # Grammar-less split",
        "check weather set alarm|1 # Double action gap",
        "good morning turn on the coffee maker|1",
    ]
    
    new_lines.append("\n# --- SEMANTIC GENERALIZATION (Implicit & Negative) ---\n")
    for neg in negatives:
        new_lines.append(neg + "\n")

    with open(output_file, "w", encoding="utf-8") as f:
        f.writelines(new_lines)

    print(f"Augmentation complete. Total lines: {len(new_lines)}")

if __name__ == "__main__":
    augment_data("data/training_data.txt", "data/training_data_augmented.txt")

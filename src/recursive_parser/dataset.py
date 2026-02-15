import torch
from torch.utils.data import Dataset
from typing import List, Tuple
import os

class SyntheticIntentDataset(Dataset):
    """
    Dataset for training the recursive splitter.
    Reads from a text file: sentence|split_index
    """
    def __init__(self, file_path: str = None):
        if file_path is None:
            file_path = "data/production/corpus.txt"
        self.samples = []
        
        if not os.path.exists(file_path):
            # Fallback for local testing if file not found
            self.samples = [("play music and turn on lights", 1)]
            return

        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                
                if "|" in line:
                    try:
                        text, idx = line.split("|")
                        text = text.strip()
                        words = text.split()
                        idx = int(idx.strip())
                        
                        # Validate index bounds: must be < len(words) - 1 ensuring split is valid
                        # -1 implies atomic (no split), which is handled separately
                        if idx != -1 and idx >= len(words) - 1:
                            continue
                        
                        # Skip length 1 sentences (no pairs to split)
                        if len(words) < 2:
                            continue
                            
                        self.samples.append((words, idx))
                    except ValueError:
                        continue

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx) -> Tuple[List[str], int]:
        words, split_idx = self.samples[idx]
        return words, split_idx

    def get_unique_words(self) -> List[str]:
        """Returns a sorted list of all unique words in the dataset."""
        unique = set()
        for words, _ in self.samples:
            unique.update(words)
        return sorted(list(unique))

def collate_fn(batch):
    """
    Custom collate function to pad variable length sequences.
    Batch: List of (List[str], int)
    """
    words_list, targets = zip(*batch)
    
    # Calculate max length for padding
    max_len = max(len(w) for w in words_list)
    
    padded_words = []
    masks = []
    
    for words in words_list:
        pad_size = max_len - len(words)
        padded_words.append(words + ["<PAD>"] * pad_size)
        masks.append([1] * len(words) + [0] * pad_size)
        
    return padded_words, torch.tensor(targets, dtype=torch.long), torch.tensor(masks, dtype=torch.bool)

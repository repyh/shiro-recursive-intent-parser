import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from .config import ModelConfig
from .model import RecursiveSplitter
from .history import HistoryVector
from .embeddings import EmbeddingLoader
from .dataset import SyntheticIntentDataset
from typing import List, Union, Dict
from torch.cuda.amp import autocast, GradScaler

class RecursiveTrainer:
    def __init__(self, config: ModelConfig = None):
        if config is None:
            config = ModelConfig()
        self.config = config
        
        self.loader = EmbeddingLoader(config)
        self.model = RecursiveSplitter(config).to(config.device)
        self.history = HistoryVector(config).to(config.device)
        self.embedding_cache: Dict[str, torch.Tensor] = {}
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            list(self.model.parameters()) + list(self.history.parameters()), 
            lr=self.config.learning_rate,
            weight_decay=0.01
        )
        self.criterion = torch.nn.CrossEntropyLoss().to(self.config.device)
        self.scaler = GradScaler(enabled=self.config.use_amp)

    def train_epoch(self, dataloader: DataLoader, scheduler=None):
        self.model.train()
        total_loss = 0
        for padded_words, targets, masks in dataloader:
            targets = targets.to(self.config.device)
            masks = masks.to(self.config.device)
            
            self.optimizer.zero_grad()
            self.history.reset()
            
            # Phase 13: Turbo Cache Lookup
            if self.config.use_cache and self.embedding_cache:
                # Use pre-computed tensors directly
                batch_embeddings = []
                for seq in padded_words:
                    seq_embs = torch.stack([self.embedding_cache[w] for w in seq])
                    batch_embeddings.append(seq_embs)
                embeddings_tensor = torch.stack(batch_embeddings).to(self.config.device)
            else:
                # Legacy slow path
                flat_words = [word for seq in padded_words for word in seq]
                all_embeddings = self.loader.get_embeddings(flat_words)
                batch_size = len(padded_words)
                seq_len = len(padded_words[0])
                embeddings_tensor = torch.tensor(all_embeddings, dtype=torch.float32).view(batch_size, seq_len, -1).to(self.config.device)
            
            context_tensor = self.history.get_context()
            context_tensor = context_tensor.expand(len(padded_words), -1).to(self.config.device)
            
            # Phase 13: AMP Forward
            with autocast(enabled=self.config.use_amp):
                scores = self.model(embeddings_tensor, context_tensor, mask=masks)
                
                # Phase 15: Map atomic targets to Ghost Logit (last index)
                # Seq_Len is embeddings_tensor.shape[1]
                # scores has shape (Batch, Seq_Len)
                # Split indices are 0 to Seq_Len-2. Ghost Logit is Seq_Len-1.
                seq_len = embeddings_tensor.shape[1]
                mapped_targets = torch.where(targets == -1, torch.tensor(seq_len - 1, device=targets.device), targets)
                
                loss = self.criterion(scores, mapped_targets)
            
            if loss is not None:
                if torch.isnan(loss):
                    print("\n!!! NaN Loss Detected !!! Stopping.")
                    print("Crash Batch Samples (Words):")
                    for i in range(min(5, len(padded_words))):
                         print(f" - {padded_words[i]}")
                    return None
                    
                # Phase 13: Scaled Backward
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(self.model.parameters()) + list(self.history.parameters()), 
                    max_norm=1.0
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                
                if scheduler:
                    scheduler.step()
                    
                total_loss += loss.item()
                
        return total_loss / len(dataloader)

    def train(self, epochs: int = None, training_file: str = None):
        if epochs is None:
            epochs = self.config.epochs
            
        from .dataset import collate_fn
        dataset = SyntheticIntentDataset(file_path=training_file)
        
        # Phase 13: Pre-compute Cache
        if self.config.use_cache:
            print("Turbo Phase 13: Pre-computing Embedding Cache...")
            unique_words = dataset.get_unique_words()
            unique_words.append("<PAD>")
            all_embs = self.loader.get_embeddings(unique_words)
            self.embedding_cache = {
                word: torch.tensor(emb, dtype=torch.float32) 
                for word, emb in zip(unique_words, all_embs)
            }
            print(f"Cache Built: {len(self.embedding_cache)} vector(s).")

        dataloader = DataLoader(
            dataset, 
            batch_size=self.config.batch_size, 
            shuffle=True,
            collate_fn=collate_fn
        )
        
        # Phase 13: OneCycle Scheduler
        steps_per_epoch = len(dataloader)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=3e-5, # Capped for stability
            epochs=epochs,
            steps_per_epoch=steps_per_epoch
        )
        
        print(f"Starting Turbo training on {self.config.device.upper()}...")
        print(f"Batch Size: {self.config.batch_size}, Samples: {len(dataset)}")
        
        # Phase 15: Debug Stability
        torch.autograd.set_detect_anomaly(True)
        
        for epoch in range(epochs):
            avg_loss = self.train_epoch(dataloader, scheduler=scheduler)
            
            if avg_loss is None:
                print("Training stopped due to instability.")
                break
                
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")
        
        self.save_model()

    def save_model(self, path: str = "model.pt"):
        """Saves the trained model weights."""
        print(f"Saving model to {path}...")
        torch.save(self.model.state_dict(), path)

if __name__ == "__main__":
    from .config import ModelConfig
    trainer = RecursiveTrainer()
    trainer.train()

import torch
from src.recursive_parser.parser import IntentParser
from src.recursive_parser.config import ModelConfig

def diagnose():
    parser = IntentParser()
    text = "brew the coffee and pour into mugs"
    words = text.split()
    
    loader = parser.loader
    history = parser.history
    
    embeddings = torch.tensor(loader.get_embeddings(words)).unsqueeze(0).to(parser.config.device)
    context = history.get_context().to(parser.config.device)
    
    scores = parser.model.forward(embeddings, context)
    
    print(f"Text: {text}")
    print(f"Words: {words}")
    print("-" * 30)
    for i in range(len(words)-1):
        emb_l = embeddings[:, i, :]
        emb_r = embeddings[:, i+1, :]
        cos = torch.nn.functional.cosine_similarity(emb_l, emb_r).item()
        
        # Lookahead sim (for Idiom Guard)
        lh_sim = 0.0
        if i > 0 and i < len(words)-1:
             emb_prev = embeddings[:, i-1, :]
             emb_next = embeddings[:, i+1, :]
             lh_sim = torch.nn.functional.cosine_similarity(emb_prev, emb_next).item()

        print(f"Junction {i} ({words[i]}|{words[i+1]}): Score {scores[0, i].item():.4f} | Cos {cos:.4f} | LookAhead {lh_sim:.4f}")
    
    print(f"Ghost Logit: {scores[0, -1].item():.4f}")

    def diag_text(t):
        w = t.split()
        e = torch.tensor(loader.get_embeddings(w)).unsqueeze(0).to(parser.config.device)
        s = parser.model.forward(e, context)
        print(f"\nText: {t}")
        for i in range(len(w)-1):
            emb_l = e[:, i, :]
            emb_r = e[:, i+1, :]
            cos = torch.nn.functional.cosine_similarity(emb_l, emb_r).item()
            lh_sim = 0.0
            if i > 0 and i < len(w)-1:
                 emb_prev = e[:, i-1, :]
                 emb_next = e[:, i+1, :]
                 lh_sim = torch.nn.functional.cosine_similarity(emb_prev, emb_next).item()
            print(f"Junction {i} ({w[i]}|{w[i+1]}): Score {s[0, i].item():.4f} | Cos {cos:.4f} | LookAhead {lh_sim:.4f}")

    diag_text("lights on music play")
    diag_text("it is cold outside turn on the heater")
    diag_text("besok kita ke mall and then buy some shoes")

if __name__ == "__main__":
    diagnose()

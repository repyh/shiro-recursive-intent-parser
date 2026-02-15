import random

def generate():
    actions = [
        ("search for", "find"), ("look for", "locate"), ("open the", "unlock the"),
        ("play the", "start the"), ("brew some", "make some"), ("clean the", "wash the"),
        ("set the", "adjust the"), ("check the", "verify the"), ("lock the", "secure the"),
        ("raise the", "lift the"), ("lower the", "drop the"), ("turn on", "activate"),
        ("turn off", "shutdown"), ("scan the", "read the"), ("upload the", "post the"),
        ("download the", "get the"), ("print the", "output the"), ("shuffle the", "mix the")
    ]
    
    objects = [
        "music", "lights", "door", "garage", "coffee", "tea", "weather", "news",
        "playlist", "volume", "brightness", "thermostat", "curtains", "blinds",
        "map", "restaurants", "hotels", "flight", "emails", "messages", "file",
        "photo", "document", "report", "alarm", "timer", "reminder", "event"
    ]
    
    conjunctions = ["and", "then", "and also", "then also", "and specifically"]
    
    samples = []
    
    # Generate Split Samples
    for _ in range(400):
        v1, _ = random.choice(actions)
        obj1 = random.choice(objects)
        conj = random.choice(conjunctions)
        v2, _ = random.choice(actions)
        obj2 = random.choice(objects)
        
        while obj2 == obj1:
            obj2 = random.choice(objects)
            
        sentence = f"{v1} {obj1} {conj} {v2} {obj2}"
        words = sentence.split()
        
        # We need to find the split index.
        # Format: split_index is the word AFTER which we split.
        # "open the door and lock the gate" -> open(0) the(1) door(2) | and(3) lock(4) ...
        # Usually we split before the conjunction or before the second verb.
        # Let's split right before the conjunction to be consistent.
        # For "v1 obj1 conj v2 obj2", v1 might be 1 or 2 words.
        
        v1_len = len(v1.split())
        split_idx = v1_len + 1 - 1 # After the object
        
        samples.append(f"{sentence} | {split_idx}")

    # Generate specialized multi-object atomic intents (Idiom-like)
    for _ in range(100):
        v, _ = random.choice(actions)
        obj1 = random.choice(objects)
        obj2 = random.choice(objects)
        while obj2 == obj1:
            obj2 = random.choice(objects)
            
        sentence = f"{v} {obj1} and {obj2}"
        samples.append(f"{sentence} | -1")

    with open("data/power_set_data.txt", "w", encoding="utf-8") as f:
        f.write("# PHASE 16 POWER-SET: Actions and Objects\n")
        for s in samples:
            f.write(s + "\n")
            
    print(f"Generated {len(samples)} samples in data/power_set_data.txt")

if __name__ == "__main__":
    generate()

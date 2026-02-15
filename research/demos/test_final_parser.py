import json
from src.recursive_parser.parser import IntentParser

def run_tests():
    # Initialize the production-tuned parser
    parser = IntentParser()
    
    test_sentences = [
        "brew the coffee and pour into mugs",             # Action Junction (Explicit)
        "mac and cheese for dinner please",               # Idiom (Atomic)
        "lights on music play",                           # implicit Transition
        "besok kita ke mall and then buy some shoes",      # Code-switching (Jaksel)
        "fish and chips",                                 # Idiom (Atomic)
        "close the window lock the door",                 # Implicit Transition
        "it is cold outside turn on the heater",          # Multi-intent sequence
        "rock and roll all night",                        # Idiom (Atomic)
    ]
    
    print("\n" + "="*60)
    print("      FINAL PRODUCTION RECURSIVE PARSER DEMO")
    print("="*60)
    
    for text in test_sentences:
        parser = IntentParser() # Reset for each sample
        result = parser.parse(text)
        print(f"\n[INPUT]: {text}")
        
        if result["type"] == "composite":
            print(f"[TYPE]: COMPOSITE (Score: {result.get('split_score', 0):.4f})")
            
            # Simple recursive printer for the tree
            def print_tree(node, level=0):
                indent = "  " * level
                if node["type"] == "atomic":
                    print(f"{indent}└── [Atomic]: \"{node['content']}\"")
                else:
                    print(f"{indent}├── LEFT:")
                    print_tree(node["left"], level + 1)
                    print(f"{indent}└── RIGHT:")
                    print_tree(node["right"], level + 1)
            
            print_tree(result)
        else:
            print(f"[TYPE]: ATOMIC")
            print(f"└── [Content]: \"{result['content']}\"")
            
    print("\n" + "="*60)

if __name__ == "__main__":
    run_tests()

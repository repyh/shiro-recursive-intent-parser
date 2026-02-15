import sys
import os
from src.recursive_parser.parser import IntentParser

def main():
    print("\n" + "="*60)
    print("      RECURSIVE INTENT PARSER - INTERACTIVE CLI")
    print("="*60)
    print("Type your commands below. Type 'exit' or 'quit' to stop.\n")

    # Initialize the production-tuned parser
    try:
        parser = IntentParser()
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    def print_tree(node, level=0):
        indent = "  " * level
        if node["type"] == "atomic":
            print(f"{indent}└── [Atomic]: \"{node['content']}\"")
        else:
            print(f"{indent}├── LEFT:")
            print_tree(node["left"], level + 1)
            print(f"{indent}└── RIGHT:")
            print_tree(node["right"], level + 1)

    while True:
        try:
            text = input(">> ").strip()
            if not text:
                continue
            if text.lower() in ["exit", "quit"]:
                break
            
            # Reset history for each manual test to avoid 'History Pollution'
            # (In a real app, you might want to keep history for multi-turn)
            parser.history.reset()
            
            result = parser.parse(text)
            
            if result["type"] == "composite":
                print(f"[TYPE]: COMPOSITE (Score: {result.get('split_score', 0):.4f})")
                print_tree(result)
            else:
                print(f"[TYPE]: ATOMIC")
                print(f"└── [Content]: \"{result['content']}\"")
            print()
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")

    print("\nExiting CLI. Goodbye!")

if __name__ == "__main__":
    main()

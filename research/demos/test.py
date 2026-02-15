import sys
import os
import json

# Add src to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

from recursive_parser.parser import IntentParser

def run_interactive_test():
    print("--- Recursive Intent Parser Inference Mode ---")
    parser = IntentParser()
    
    examples = [
        "mac and cheese for dinner",          # IDIOM: Check if cos_sim protects it
        "salt and pepper please",              # IDIOM: Check if cos_sim protects it
        "peanut butter and jelly sandwich",    # UNSEEN IDIOM: Test generalization
        "it is raining close the sunroof",     # SEMANTIC GAP: No conjunction
        "it is dark lights on",                # SEMANTIC GAP: No conjunction
        "play music stop the alarm",           # SEMANTIC GAP: Multi-intent
        "turn on the lights and lock the door then set alarm", # COMPLEX CHAIN
        "bread and butter",                    # SIMPLE IDIOM
        "chips and salsa",                     # UNSEEN IDIOM
        "turn off the heater i am hot"         # SEMANTIC GAP: Context reversal
    ]
    
    print("\n[Trial Runs on Trained Patterns]")
    for ex in examples:
        print(f"\n→ Input: {ex}")
        result = parser.parse(ex)
        print(json.dumps(result, indent=2))
        parser.reset_session()

    print("\n[Interactive Mode - Type 'exit' to quit]")
    while True:
        try:
            user_input = input("\nEnter sentence to parse: ")
            if user_input.lower() == 'exit':
                break
            
            result = parser.parse(user_input)
            print(json.dumps(result, indent=2))
            
            # For multi-turn simulation, we don't reset_session here
            # so the next input uses the current history vector.
            # But for clean single-parse tests, you might want to reset.
            # parser.reset_session() 
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    run_interactive_test()

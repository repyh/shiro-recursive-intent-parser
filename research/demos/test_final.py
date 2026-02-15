import torch
import sys
import os
import json

# Add src to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

from recursive_parser.parser import IntentParser

def test_final_logic():
    parser = IntentParser()
    
    test_sentences = [
        "cook some mac and cheese and then turn off the oven",
        "play some rock and roll but not too loud",
        "salt and pepper are on the table and i am hungry",
        "order fish and chips and chips and salsa",
        "it is dark lights on",
        "turn on the heater then close the window"
    ]
    
    print("\n" + "="*50)
    print("PHASE 11: FINAL RECURSIVE TEST SUITE")
    print("="*50)
    
    for text in test_sentences:
        print(f"\n→ INPUT: {text}")
        result = parser.parse(text)
        print(json.dumps(result, indent=2))
        print("-" * 30)

if __name__ == "__main__":
    test_final_logic()

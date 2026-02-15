import torch
import sys
import os
import json

# Add src to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

from recursive_parser.parser import IntentParser

def comprehensive_bench():
    parser = IntentParser()
    
    test_cases = [
        # Idioms (Phase 11 Protected)
        "mac and cheese",
        "salt and pepper",
        "bread and butter",
        "peanut butter and jelly sandwich",
        "fish and chips",
        "rock and roll",
        "trial and error",
        "safe and sound",
        "back and forth",
        
        # Semantic Gaps (Phase 10 Sensitivity)
        "it is dark lights on",
        "i am hot turn off the heater",
        "it is raining close the windows",
        "someone is at the door show camera",
        
        # Complex Chains (Recursive Logic)
        "turn on the lights then lock the door and set the alarm",
        "play music stop the timer and start a new one",
        "open the curtains then cook some mac and cheese and finally brew some coffee",
        
        # Adversarial/Mixed
        "cook mac and cheese then play rock and roll",
        "i want a peanut butter and jelly sandwich but no bread and butter",
        "it is cold heater on and close the sunroof then play jazz",
        
        # Basic Atomic
        "turn off the lights",
        "whats the weather",
        "play jazz"
    ]
    
    results = {}
    
    print(f"Running {len(test_cases)} test cases...")
    
    for text in test_cases:
        print(f"Parsing: {text}")
        result = parser.parse(text)
        results[text] = result
        
    output_path = "test_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ All results saved to {os.path.abspath(output_path)}")

if __name__ == "__main__":
    comprehensive_bench()

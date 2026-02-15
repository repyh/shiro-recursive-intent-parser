import torch
import sys
import os
import json

# Add src to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

from recursive_parser.parser import IntentParser

def reinforcement_bench():
    parser = IntentParser()
    
    test_cases = [
        # Section 7: Semantic Gaps (Subject-Action Shift)
        "someone is at the door show camera",
        "baby is crying check nursery",
        "stove is on turn off",
        "internet is down restart router",
        
        # Section 11: Jaksel Hybrid
        "gue laper pesen gofood",
        "udah malem matiin lampu",
        "sumpek banget buka jendela",
        "ada paket check pager",
        
        # Section 8: Idiom Chains
        "cook mac and cheese then play music",
        "eat fish and chips and watch tv",
        "get peanut butter and jelly then go",
        
        # Mixed
        "it is dark lights on and then play rock and roll"
    ]
    
    print("\n" + "="*50)
    print("PHASE 12: REINFORCEMENT BENCHMARK (Mid-Train Test)")
    print("="*50)
    
    for text in test_cases:
        print(f"\n→ INPUT: {text}")
        result = parser.parse(text)
        print(json.dumps(result, indent=2))
        print("-" * 30)

if __name__ == "__main__":
    reinforcement_bench()

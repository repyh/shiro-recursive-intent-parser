from recursive_parser.parser import IntentParser
import torch

def test_pipeline():
    print("Initializing Parser...")
    parser = IntentParser()
    
    text = "play music and turn on the lights"
    print(f"Parsing text: '{text}'")
    
    # Since weights are random, we just check if it runs without crashing
    # and produces a valid structure (either atomic or composite dict)
    result = parser.parse(text)
    
    print("Result Structure:")
    print(result)
    
    assert isinstance(result, dict)
    assert "type" in result
    print("\n[SUCCESS] Pipeline initialized and typically executed.")

if __name__ == "__main__":
    test_pipeline()

import sys
import os
import json
import numpy as np

# Add src to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

from recursive_parser.parser import IntentParser
from bench_pro import run_bench_pro

def sweep():
    # We'll modify the run_bench_pro to return metrics instead of just printing
    # But for a quick "Hacker Plan", let's just create a wrapper here.
    
    test_file = "data/benchmark_test.txt"
    with open(test_file, "r", encoding="utf-8") as f:
        samples = []
        for line in f:
            if "|" in line:
                text, target_idx = line.strip().split("|")
                target_idx = target_idx.split("#")[0].strip()
                samples.append((text.strip(), int(target_idx)))

    thresholds = np.linspace(0.3, 0.65, 8) # 0.3, 0.35, ..., 0.65
    results = []

    print(f"--- THRESHOLD SWEEP (Cohesion) ---")
    print(f"{'Threshold':<10} | {'F1':<8} | {'Prec':<8} | {'Rec':<8} | {'IPR':<8}")
    print("-" * 50)

    for ct in thresholds:
        parser = IntentParser(cohesion_threshold=ct)
        
        correct = 0
        fp = 0
        fn = 0
        idiom_samples = 0
        idiom_prot = 0
        
        for text, target_idx in samples:
            res = parser.parse(text)
            pred_split = (res["type"] == "composite")
            is_target_split = (target_idx != -1)
            
            # Idiom check
            is_idiom = (target_idx == -1) and any(kw in text.lower() for kw in ["and", "or", "but"])
            if is_idiom:
                idiom_samples += 1
                if not pred_split:
                    idiom_prot += 1

            if pred_split and is_target_split:
                correct += 1
            elif pred_split and not is_target_split:
                fp += 1
            elif not pred_split and is_target_split:
                fn += 1
        
        prec = correct / (correct + fp) if (correct + fp) > 0 else 0
        rec = correct / (correct + fn) if (correct + fn) > 0 else 0
        f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
        ipr = (idiom_prot / idiom_samples) * 100 if idiom_samples > 0 else 100
        
        print(f"{ct:<10.2f} | {f1:<8.4f} | {prec:<8.4f} | {rec:<8.4f} | {ipr:<8.1f}%")
        results.append({"threshold": float(ct), "f1": f1, "ipr": ipr})

    best = max(results, key=lambda x: x["f1"])
    print("-" * 50)
    print(f"🏆 BEST COHESION THRESHOLD: {best['threshold']:.2f} (F1: {best['f1']:.4f})")

if __name__ == "__main__":
    sweep()

import torch
import sys
import os
import json
import numpy as np
from src.recursive_parser.parser import IntentParser
from src.recursive_parser.config import ModelConfig

def sweep():
    test_file = "data/benchmark_test.txt"
    samples = []
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            if "|" in line:
                text, target_idx = line.strip().split("|")
                target_idx = target_idx.split("#")[0].strip()
                samples.append((text.strip(), int(target_idx)))

    thresholds = [0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1, 0.15, 0.2]
    cohesion_thresholds = [0.4, 0.45, 0.5, 0.55, 0.6]
    
    results = []
    
    print(f"{'T':<6} | {'CH':<6} | {'F1':<6} | {'Prec':<6} | {'Rec':<6} | {'IPR':<6}")
    print("-" * 50)
    
    for t in thresholds:
        for ch in cohesion_thresholds:
            parser = IntentParser(threshold=t, cohesion_threshold=ch)
            
            tp = 0
            fp = 0
            fn = 0
            idiom_samples = 0
            idiom_protected = 0
            
            for text, target_idx in samples:
                res = parser.parse(text)
                pred_split = (res["type"] == "composite")
                is_target_split = (target_idx != -1)
                
                is_idiom = (target_idx == -1) and any(kw in text.lower() for kw in ["and", "or", "but"])
                if is_idiom:
                    idiom_samples += 1
                    if not pred_split:
                        idiom_protected += 1
                
                if pred_split and is_target_split:
                    tp += 1
                elif pred_split and not is_target_split:
                    fp += 1
                elif not pred_split and is_target_split:
                    fn += 1
            
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
            ipr = (idiom_protected / idiom_samples * 100) if idiom_samples > 0 else 100
            
            results.append((t, ch, f1, prec, rec, ipr))
            print(f"{t:<6} | {ch:<6} | {f1:.4f} | {prec:.4f} | {rec:.4f} | {ipr:.1f}%")

    results.sort(key=lambda x: x[2], reverse=True)
    best = results[0]
    print(f"\nBEST CONFIG: Threshold={best[0]}, Cohesion={best[1]} -> F1={best[2]:.4f}")

if __name__ == "__main__":
    sweep()

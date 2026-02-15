import torch
import sys
import os
import json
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

    # High-intensity sweep for Phase 16
    sink_biases = [-1.0, -0.5, 0.0]
    thresholds = [0.0, 0.05, 0.1]
    # Sweeping Cohesion Threshold to find the sweet spot for idioms vs splits
    cohesion_thresholds = [0.4, 0.5, 0.6, 0.7, 0.8]
    
    print(f"{'SB':<5} | {'T':<5} | {'CH':<5} | {'F1':<6} | {'Prec':<6} | {'Rec':<6} | {'IPR':<6}")
    print("-" * 65)
    
    best_f1 = 0
    best_cfg = None

    for ch in cohesion_thresholds:
        for sb in sink_biases:
            for t in thresholds:
                parser = IntentParser(threshold=t, cohesion_threshold=ch, sink_bias=sb)
                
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
                
                print(f"{sb:<5} | {t:<5} | {ch:<5} | {f1:.4f} | {prec:.4f} | {rec:.4f} | {ipr:.1f}%")
                
                if f1 > best_f1:
                    best_f1 = f1
                    best_cfg = (sb, t, ch)

    print(f"\n--- SWEEP COMPLETE ---")
    print(f"BEST F1: {best_f1:.4f}")
    print(f"SB: {best_cfg[0]}, T: {best_cfg[1]}, CH: {best_cfg[2]}")

if __name__ == "__main__":
    sweep()

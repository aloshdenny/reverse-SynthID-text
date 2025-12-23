#!/usr/bin/env python3
"""
Simple test to demonstrate SynthID watermark removal.

This script:
1. Generates watermarked text using SynthID
2. Analyzes the watermark
3. Applies removal techniques
4. Verifies the watermark is reduced/removed
"""

import sys
import os

# Add synthid_text to path
sys.path.insert(0, '/Users/aloshdenny/vscode/synthid-text/src')

import torch
from typing import Optional

def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda:0')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

DEVICE = get_device()
print(f"Using device: {DEVICE}")


def generate_watermarked_text(prompt: str, max_length: int = 100) -> str:
    """Generate watermarked text using SynthID mixin."""
    import transformers
    from synthid_text import synthid_mixin
    
    print("Loading watermarked model (GPT-2)...")
    
    # Use the watermarked model
    model = synthid_mixin.SynthIDGPT2LMHeadModel.from_pretrained(
        'gpt2',
        device_map='auto' if str(DEVICE).startswith('cuda') else None,
    )
    if not str(DEVICE).startswith('cuda'):
        model = model.to(DEVICE)
    
    tokenizer = transformers.AutoTokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    inputs = tokenizer(prompt, return_tensors='pt', padding=True).to(DEVICE)
    
    print("Generating watermarked text...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            do_sample=True,
            max_length=max_length,
            temperature=0.7,
            top_k=40,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text


def generate_unwatermarked_text(prompt: str, max_length: int = 100) -> str:
    """Generate text without watermark for comparison."""
    import transformers
    
    print("Loading base model (GPT-2 without watermark)...")
    
    model = transformers.GPT2LMHeadModel.from_pretrained('gpt2')
    model = model.to(DEVICE)
    
    tokenizer = transformers.AutoTokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    inputs = tokenizer(prompt, return_tensors='pt', padding=True).to(DEVICE)
    
    print("Generating unwatermarked text...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            do_sample=True,
            max_length=max_length,
            temperature=0.7,
            top_k=40,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text


def detect_watermark(text: str) -> dict:
    """Detect watermark in text."""
    import transformers
    from synthid_text import logits_processing, synthid_mixin
    import numpy as np
    
    tokenizer = transformers.AutoTokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    config = synthid_mixin.DEFAULT_WATERMARKING_CONFIG
    
    logits_proc = logits_processing.SynthIDLogitsProcessor(
        **config,
        top_k=40,
        temperature=0.7,
    )
    
    tokens = tokenizer(
        text, return_tensors='pt', padding=True, truncation=True, max_length=512
    ).input_ids.to(DEVICE)
    
    g_values = logits_proc.compute_g_values(tokens)
    g_np = g_values.cpu().numpy()
    
    mean_g = g_np.mean()
    
    # Statistical significance
    from scipy import stats
    flat_g = g_np.flatten()
    t_stat, p_value = stats.ttest_1samp(flat_g, 0.5)
    
    return {
        'mean_g': mean_g,
        't_stat': t_stat,
        'p_value': p_value,
        'is_watermarked': p_value < 0.05 and t_stat > 0,
        'num_tokens': tokens.shape[1],
    }


def apply_perturbation_attack(text: str, rate: float = 0.3) -> str:
    """Apply token perturbation attack."""
    from reverse_synthid import TokenPerturbationAttack
    
    attack = TokenPerturbationAttack()
    return attack.perturb(text, substitution_rate=rate, insertion_rate=rate/2)


def main():
    print("="*60)
    print("SynthID Watermark Removal Test")
    print("="*60)
    
    prompt = "The future of artificial intelligence is"
    
    # Step 1: Generate watermarked text
    print("\n[1] Generating watermarked text...")
    watermarked_text = generate_watermarked_text(prompt, max_length=150)
    print(f"\nWatermarked text:\n{watermarked_text}")
    
    # Step 2: Detect watermark
    print("\n[2] Detecting watermark in original text...")
    result = detect_watermark(watermarked_text)
    print(f"Mean g-value: {result['mean_g']:.4f} (expected ~0.5 without watermark)")
    print(f"T-statistic: {result['t_stat']:.4f}")
    print(f"P-value: {result['p_value']:.6f}")
    print(f"Is watermarked: {result['is_watermarked']}")
    
    # Step 3: Apply perturbation attack
    print("\n[3] Applying perturbation attack...")
    attacked_text = apply_perturbation_attack(watermarked_text, rate=0.3)
    print(f"\nAttacked text:\n{attacked_text}")
    
    # Step 4: Detect watermark after attack
    print("\n[4] Detecting watermark after attack...")
    result_after = detect_watermark(attacked_text)
    print(f"Mean g-value: {result_after['mean_g']:.4f}")
    print(f"T-statistic: {result_after['t_stat']:.4f}")
    print(f"P-value: {result_after['p_value']:.6f}")
    print(f"Is watermarked: {result_after['is_watermarked']}")
    
    # Step 5: Compare with unwatermarked text
    print("\n[5] Generating baseline (unwatermarked) text...")
    unwatermarked_text = generate_unwatermarked_text(prompt, max_length=150)
    print(f"\nUnwatermarked text:\n{unwatermarked_text}")
    
    print("\n[6] Detecting watermark in baseline...")
    result_baseline = detect_watermark(unwatermarked_text)
    print(f"Mean g-value: {result_baseline['mean_g']:.4f}")
    print(f"T-statistic: {result_baseline['t_stat']:.4f}")
    print(f"P-value: {result_baseline['p_value']:.6f}")
    print(f"Is watermarked: {result_baseline['is_watermarked']}")
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"{'Condition':<25} {'Mean G':<10} {'Watermarked?':<15}")
    print("-"*50)
    print(f"{'Original (watermarked)':<25} {result['mean_g']:<10.4f} {str(result['is_watermarked']):<15}")
    print(f"{'After attack':<25} {result_after['mean_g']:<10.4f} {str(result_after['is_watermarked']):<15}")
    print(f"{'Baseline (no watermark)':<25} {result_baseline['mean_g']:<10.4f} {str(result_baseline['is_watermarked']):<15}")
    
    # Calculate reduction
    reduction = (result['mean_g'] - result_after['mean_g']) / (result['mean_g'] - 0.5) * 100
    print(f"\nWatermark signal reduction: {reduction:.1f}%")


if __name__ == '__main__':
    main()

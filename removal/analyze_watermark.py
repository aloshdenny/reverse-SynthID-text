#!/usr/bin/env python3
"""
SynthID Watermark Analysis Tool

This tool analyzes text to detect SynthID watermarks and provides detailed
information about the watermark signal strength at different positions.

This is useful for:
1. Understanding where the watermark signal is strongest
2. Identifying which tokens carry the most watermark information
3. Developing targeted attacks on specific positions

Based on: https://github.com/google-deepmind/synthid-text
"""

import sys
import torch
import numpy as np
from typing import List, Tuple, Optional
import argparse


def get_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        return torch.device('cuda:0')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


DEVICE = get_device()


# Default SynthID configuration
DEFAULT_CONFIG = {
    "ngram_len": 5,
    "keys": [
        654, 400, 836, 123, 340, 443, 597, 160, 57, 29,
        590, 639, 13, 715, 468, 990, 966, 226, 324, 585,
        118, 504, 421, 521, 129, 669, 732, 225, 90, 960,
    ],
    "context_history_size": 1024,
}


class SynthIDAnalyzer:
    """
    Analyzes SynthID watermark patterns in text.
    
    Key insight: SynthID works by computing g-values (0 or 1) for each token
    based on the hash of:
    - The previous (ngram_len - 1) tokens (context)
    - The current token
    - A watermarking key
    
    Watermarked text will have biased g-values (mean > 0.5) because the
    generation process favors tokens with g-value = 1.
    """
    
    def __init__(
        self,
        tokenizer_name: str = "gpt2",
        ngram_len: int = 5,
        keys: List[int] = None,
        device: torch.device = DEVICE,
    ):
        """
        Initialize analyzer.
        
        Args:
            tokenizer_name: HuggingFace tokenizer to use
            ngram_len: N-gram length for watermarking
            keys: Watermarking keys
            device: Torch device
        """
        try:
            import transformers
            sys.path.insert(0, '/Users/aloshdenny/vscode/synthid-text/src')
            from synthid_text import logits_processing
        except ImportError as e:
            raise ImportError(
                "Please install requirements: pip install transformers\n"
                f"Error: {e}"
            )
        
        self.device = device
        self.ngram_len = ngram_len
        self.keys = keys or DEFAULT_CONFIG["keys"]
        
        # Load tokenizer
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Create logits processor for g-value computation
        self.logits_processor = logits_processing.SynthIDLogitsProcessor(
            ngram_len=ngram_len,
            keys=self.keys,
            context_history_size=DEFAULT_CONFIG["context_history_size"],
            temperature=1.0,
            top_k=40,
            device=device,
        )
        
        print(f"Analyzer initialized with {len(self.keys)} watermarking keys")
        print(f"N-gram length: {ngram_len}")
        print(f"Device: {device}")
    
    def tokenize(self, text: str) -> torch.LongTensor:
        """Tokenize text."""
        tokens = self.tokenizer(
            text,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=2048,
        )
        return tokens.input_ids.to(self.device)
    
    def decode_tokens(self, token_ids: torch.LongTensor) -> List[str]:
        """Decode token IDs to strings."""
        return [self.tokenizer.decode([t]) for t in token_ids[0]]
    
    def compute_g_values(self, token_ids: torch.LongTensor) -> torch.Tensor:
        """
        Compute g-values for each token position.
        
        Returns:
            G-values tensor of shape [batch, seq_len - (ngram_len-1), depth]
        """
        return self.logits_processor.compute_g_values(token_ids)
    
    def analyze(self, text: str) -> dict:
        """
        Perform full watermark analysis on text.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with analysis results
        """
        # Tokenize
        token_ids = self.tokenize(text)
        tokens = self.decode_tokens(token_ids)
        
        # Compute g-values
        g_values = self.compute_g_values(token_ids)
        
        # g_values shape: [1, seq_len - (ngram_len-1), depth]
        g_values_np = g_values.cpu().numpy()[0]
        
        # Compute statistics
        mean_per_position = g_values_np.mean(axis=1)  # Mean across depth
        mean_per_depth = g_values_np.mean(axis=0)     # Mean across positions
        overall_mean = g_values_np.mean()
        
        # Compute EOS mask
        eos_mask = self.logits_processor.compute_eos_token_mask(
            token_ids, self.tokenizer.eos_token_id
        )
        
        # Compute context repetition mask
        context_mask = self.logits_processor.compute_context_repetition_mask(token_ids)
        
        # Identify high-watermark positions (mean g-value > 0.7)
        high_wm_positions = np.where(mean_per_position > 0.7)[0]
        
        # Identify low-watermark positions (mean g-value < 0.3)
        low_wm_positions = np.where(mean_per_position < 0.3)[0]
        
        # Statistical test for watermark
        from scipy import stats
        expected_mean = 0.5
        t_stat, p_value = stats.ttest_1samp(mean_per_position, expected_mean)
        
        results = {
            'text': text,
            'num_tokens': len(tokens),
            'num_analyzed_tokens': len(mean_per_position),
            'tokens': tokens,
            'g_values': g_values_np,
            'mean_g_per_position': mean_per_position,
            'mean_g_per_depth': mean_per_depth,
            'overall_mean_g': overall_mean,
            'std_g': g_values_np.std(),
            'high_watermark_positions': high_wm_positions.tolist(),
            'low_watermark_positions': low_wm_positions.tolist(),
            't_statistic': t_stat,
            'p_value': p_value,
            'is_watermarked': p_value < 0.05 and t_stat > 0,
            'confidence': 1 - p_value if t_stat > 0 else p_value,
        }
        
        return results
    
    def print_analysis(self, results: dict, verbose: bool = True):
        """Print analysis results in a readable format."""
        print("\n" + "="*60)
        print("SYNTHID WATERMARK ANALYSIS REPORT")
        print("="*60)
        
        print(f"\nText length: {len(results['text'])} characters")
        print(f"Total tokens: {results['num_tokens']}")
        print(f"Analyzed tokens: {results['num_analyzed_tokens']}")
        
        print(f"\n--- Watermark Signal ---")
        print(f"Overall mean g-value: {results['overall_mean_g']:.4f}")
        print(f"Standard deviation: {results['std_g']:.4f}")
        print(f"Expected (no watermark): 0.5000")
        
        print(f"\n--- Statistical Test ---")
        print(f"T-statistic: {results['t_statistic']:.4f}")
        print(f"P-value: {results['p_value']:.6f}")
        
        print(f"\n--- Verdict ---")
        if results['is_watermarked']:
            print(f"⚠️  TEXT IS LIKELY WATERMARKED (confidence: {results['confidence']*100:.1f}%)")
        else:
            print(f"✓  TEXT IS LIKELY NOT WATERMARKED")
        
        print(f"\n--- Position Analysis ---")
        print(f"High-watermark positions (g > 0.7): {len(results['high_watermark_positions'])}")
        print(f"Low-watermark positions (g < 0.3): {len(results['low_watermark_positions'])}")
        
        if verbose and len(results['mean_g_per_position']) > 0:
            print(f"\n--- G-value per depth layer ---")
            for i, mean_g in enumerate(results['mean_g_per_depth']):
                bar = "█" * int(mean_g * 40) + "░" * int((1-mean_g) * 40)
                print(f"  Layer {i+1:2d}: {mean_g:.4f} |{bar}|")
        
        if verbose and len(results['high_watermark_positions']) > 0:
            print(f"\n--- High watermark tokens ---")
            tokens = results['tokens']
            for pos in results['high_watermark_positions'][:10]:
                # Adjust for ngram offset
                token_pos = pos + self.ngram_len - 1
                if token_pos < len(tokens):
                    token = tokens[token_pos]
                    g_mean = results['mean_g_per_position'][pos]
                    print(f"  Position {token_pos}: '{token}' (g={g_mean:.3f})")
        
        print("\n" + "="*60)
    
    def find_optimal_substitutions(
        self,
        text: str,
        top_k: int = 10
    ) -> List[Tuple[int, str, str, float]]:
        """
        Find tokens that, if changed, would most reduce watermark signal.
        
        Args:
            text: Text to analyze
            top_k: Number of substitutions to return
            
        Returns:
            List of (position, original_token, suggested_substitute, g_reduction)
        """
        results = self.analyze(text)
        
        # Find positions with highest g-values (strongest watermark signal)
        positions = np.argsort(results['mean_g_per_position'])[::-1][:top_k]
        
        substitutions = []
        for pos in positions:
            token_pos = pos + self.ngram_len - 1
            if token_pos < len(results['tokens']):
                original = results['tokens'][token_pos]
                g_value = results['mean_g_per_position'][pos]
                
                # Suggest replacement (would need a synonym database in practice)
                substitutions.append({
                    'position': token_pos,
                    'token': original,
                    'g_value': g_value,
                    'priority': 'high' if g_value > 0.7 else 'medium'
                })
        
        return substitutions


def main():
    parser = argparse.ArgumentParser(
        description="Analyze SynthID watermarks in text"
    )
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='Input file or text string')
    parser.add_argument('--model', type=str, default='gpt2',
                        help='Tokenizer model (default: gpt2)')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Show detailed analysis')
    parser.add_argument('--substitutions', '-s', action='store_true',
                        help='Show suggested substitutions')
    
    args = parser.parse_args()
    
    # Read input
    try:
        with open(args.input, 'r') as f:
            text = f.read().strip()
    except FileNotFoundError:
        # Treat as direct text input
        text = args.input
    
    # Analyze
    analyzer = SynthIDAnalyzer(tokenizer_name=args.model)
    results = analyzer.analyze(text)
    analyzer.print_analysis(results, verbose=args.verbose)
    
    if args.substitutions:
        print("\n--- Suggested Substitutions ---")
        subs = analyzer.find_optimal_substitutions(text)
        for sub in subs:
            print(f"  Position {sub['position']}: '{sub['token']}' "
                  f"(g={sub['g_value']:.3f}, priority={sub['priority']})")


if __name__ == '__main__':
    main()

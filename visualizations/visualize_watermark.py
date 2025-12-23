#!/usr/bin/env python3
"""
SynthID Watermark Visualization Tool - Enhanced Version

Creates beautiful visual representations of watermark strength per word,
similar to the official SynthID visualization style.

- Watermarked text: Red/Orange/Pink colors indicate high watermark signal
- Clean text: Blue/Cyan/Green colors indicate low/no watermark signal
"""

import sys
import os
import argparse
import numpy as np
import torch
from typing import List, Tuple, Optional
from PIL import Image, ImageDraw, ImageFont
import transformers

from src.synthid_text import logits_processing


def get_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        return torch.device('cuda:0')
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


class EnhancedWatermarkVisualizer:
    """
    Enhanced visualizer for SynthID watermark strength per token/word.
    Creates images in the style of the official SynthID paper.
    """
    
    def __init__(
        self,
        tokenizer_name: str = "google/gemma-2b-it",
        ngram_len: int = 5,
        keys: List[int] = None,
        device: torch.device = DEVICE,
    ):
        self.device = device
        self.ngram_len = ngram_len
        self.keys = keys or DEFAULT_CONFIG["keys"]
        self.is_gemma = 'gemma' in tokenizer_name.lower()
        
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.logits_processor = logits_processing.SynthIDLogitsProcessor(
            ngram_len=ngram_len,
            keys=self.keys,
            context_history_size=DEFAULT_CONFIG["context_history_size"],
            temperature=1.0,
            top_k=40,
            device=device,
        )
        
        print(f"Enhanced visualizer initialized with {tokenizer_name} on {device}")
    
    def compute_word_scores(self, text: str) -> Tuple[List[str], List[float]]:
        """Compute watermark score for each word."""
        # Tokenize
        tokens = self.tokenizer(
            text,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=2048,
        )
        token_ids = tokens.input_ids.to(self.device)
        
        # Decode individual tokens
        token_strings = [self.tokenizer.decode([t]) for t in token_ids[0]]
        
        # Compute g-values
        g_values = self.logits_processor.compute_g_values(token_ids)
        g_np = g_values.cpu().numpy()[0]
        mean_g_per_position = g_np.mean(axis=1)
        
        # Pad scores for initial tokens
        num_tokens = len(token_strings)
        scores = [0.5] * (self.ngram_len - 1) + list(mean_g_per_position)
        scores = scores[:num_tokens]
        
        # Aggregate to words
        words = []
        word_scores = []
        current_word = ""
        current_scores = []
        
        for token, score in zip(token_strings, scores):
            if token.startswith(' ') or token.startswith('Ġ'):
                if current_word:
                    words.append(current_word)
                    word_scores.append(np.mean(current_scores) if current_scores else 0.5)
                current_word = token.strip().replace('Ġ', '')
                current_scores = [score]
            else:
                current_word += token.replace('Ġ', '')
                current_scores.append(score)
        
        if current_word:
            words.append(current_word)
            word_scores.append(np.mean(current_scores) if current_scores else 0.5)
        
        return words, word_scores
    
    def get_watermarked_color(self, score: float) -> Tuple[int, int, int]:
        """
        Color scheme for watermarked text (matching official SynthID style).
        High scores = Red/Orange/Pink (strong watermark)
        Medium scores = Orange/Yellow  
        Low scores = Navy/Dark blue (weak signal)
        """
        score = max(0.0, min(1.0, score))
        
        if score >= 0.7:
            # Strong watermark: Coral/Salmon pink
            t = (score - 0.7) / 0.3
            r = 255
            g = int(130 - t * 50)  # 130 to 80
            b = int(120 - t * 40)  # 120 to 80
        elif score >= 0.55:
            # Medium-high: Orange
            t = (score - 0.55) / 0.15
            r = 255
            g = int(180 - t * 50)  # 180 to 130
            b = int(50 + t * 70)   # 50 to 120
        elif score >= 0.45:
            # Neutral: No highlight (return None handled separately)
            r, g, b = 0, 0, 0  # Will not be highlighted
        else:
            # Low: Navy blue
            t = score / 0.45
            r = int(50 + t * 30)   # 50 to 80
            g = int(60 + t * 40)   # 60 to 100
            b = int(120 + t * 60)  # 120 to 180
        
        return (r, g, b)
    
    def get_clean_color(self, score: float) -> Tuple[int, int, int]:
        """
        Color scheme for clean text.
        All in blue/cyan/teal spectrum.
        """
        score = max(0.0, min(1.0, score))
        
        if score >= 0.6:
            # Slightly higher: Teal
            t = (score - 0.6) / 0.4
            r = int(70 + t * 30)
            g = int(180 + t * 40)
            b = int(180 + t * 40)
        elif score >= 0.4:
            # Neutral: Light blue
            t = (score - 0.4) / 0.2
            r = int(100 + t * 20)
            g = int(160 + t * 20)
            b = int(220 + t * 20)
        else:
            # Low: Deeper blue
            t = score / 0.4
            r = int(60 + t * 40)
            g = int(100 + t * 60)
            b = int(180 + t * 40)
        
        return (r, g, b)
    
    def should_highlight(self, score: float, is_watermarked: bool) -> bool:
        """Determine if a word should be highlighted based on score."""
        if is_watermarked:
            # Highlight if clearly above or below neutral
            return score >= 0.55 or score <= 0.4
        else:
            # For clean text, highlight everything in blue spectrum
            return True
    
    def create_visualization(
        self,
        text: str,
        output_path: str,
        is_watermarked: bool = True,
        title: str = None,
        width: int = 1400,
        font_size: int = 32,
        padding: int = 50,
        line_spacing: int = 25,
    ) -> Tuple[str, float]:
        """
        Create beautiful visualization matching SynthID paper style.
        """
        words, word_scores = self.compute_word_scores(text)
        mean_score = np.mean(word_scores)
        
        # Load font
        font = self._load_font(font_size)
        small_font = self._load_font(font_size - 10)
        
        # Background color (light blue like official SynthID)
        bg_color = (120, 165, 220)
        
        # Calculate layout
        max_width = width - 2 * padding
        lines = self._layout_text(words, word_scores, font, max_width, font_size)
        
        # Calculate height
        line_height = font_size + line_spacing + 20
        title_height = 100 if title else 0
        stats_height = 50
        legend_height = 80
        height = title_height + stats_height + len(lines) * line_height + legend_height + padding * 2
        
        # Create image
        img = Image.new('RGB', (width, height), bg_color)
        draw = ImageDraw.Draw(img)
        
        y = padding
        
        # Draw title
        if title:
            title_bg = (80, 130, 190) if is_watermarked else (70, 140, 170)
            draw.rectangle([0, 0, width, title_height - 10], fill=title_bg)
            draw.text((padding, 30), title, fill=(255, 255, 255), font=font)
            y = title_height
        
        # Draw stats
        status = "🔴 WATERMARKED" if is_watermarked else "🟢 CLEANED"
        stats_text = f"{status}  |  Mean G-value: {mean_score:.4f}  |  Words: {len(words)}"
        draw.text((padding, y), stats_text, fill=(40, 60, 100), font=small_font)
        y += stats_height
        
        # Draw words
        color_fn = self.get_watermarked_color if is_watermarked else self.get_clean_color
        text_color_default = (50, 70, 120)  # Dark blue for unhighlighted
        
        for line in lines:
            x = padding
            for word, score in line:
                # Get word dimensions
                try:
                    bbox = draw.textbbox((0, 0), word, font=font)
                    word_width = bbox[2] - bbox[0]
                    word_height = bbox[3] - bbox[1]
                except:
                    word_width = len(word) * (font_size * 0.55)
                    word_height = font_size
                
                box_pad = 8
                
                if self.should_highlight(score, is_watermarked):
                    # Draw colored background
                    bg_rgb = color_fn(score)
                    draw.rectangle(
                        [x - box_pad, y - box_pad//2, 
                         x + word_width + box_pad, y + word_height + box_pad],
                        fill=bg_rgb
                    )
                    
                    # Text color based on background brightness
                    brightness = (bg_rgb[0] * 299 + bg_rgb[1] * 587 + bg_rgb[2] * 114) / 1000
                    text_color = (30, 50, 90) if brightness > 140 else (255, 255, 255)
                else:
                    text_color = text_color_default
                
                # Draw word
                draw.text((x, y), word, fill=text_color, font=font)
                
                x += word_width + font_size // 2 + 10
            
            y += line_height
        
        # Draw legend
        legend_y = height - legend_height
        draw.rectangle([0, legend_y, width, height], fill=(80, 130, 190))
        
        self._draw_legend(draw, padding, legend_y + 15, small_font, is_watermarked)
        
        # Save
        img.save(output_path, quality=95)
        print(f"Saved: {output_path}")
        
        return output_path, mean_score
    
    def _load_font(self, size: int) -> ImageFont.FreeTypeFont:
        """Load a good font."""
        font_paths = [
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/SFNSText.ttf",
            "/System/Library/Fonts/SFNS.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "C:\\Windows\\Fonts\\arial.ttf",
        ]
        for fp in font_paths:
            if os.path.exists(fp):
                try:
                    return ImageFont.truetype(fp, size)
                except:
                    pass
        return ImageFont.load_default()
    
    def _layout_text(
        self, 
        words: List[str], 
        scores: List[float], 
        font: ImageFont.FreeTypeFont,
        max_width: int,
        font_size: int
    ) -> List[List[Tuple[str, float]]]:
        """Layout words into lines."""
        lines = []
        current_line = []
        current_width = 0
        space_width = font_size // 2 + 10
        
        for word, score in zip(words, scores):
            word_width = len(word) * (font_size * 0.55) + 20
            
            if current_width + word_width > max_width and current_line:
                lines.append(current_line)
                current_line = [(word, score)]
                current_width = word_width
            else:
                current_line.append((word, score))
                current_width += word_width + space_width
        
        if current_line:
            lines.append(current_line)
        
        return lines
    
    def _draw_legend(
        self,
        draw: ImageDraw.Draw,
        x: int,
        y: int,
        font: ImageFont.FreeTypeFont,
        is_watermarked: bool
    ):
        """Draw color legend."""
        if is_watermarked:
            items = [
                ((255, 100, 90), "High Signal"),
                ((255, 160, 80), "Medium Signal"),
                ((60, 80, 150), "Low Signal"),
            ]
        else:
            items = [
                ((100, 200, 200), "Clean"),
                ((120, 180, 240), "Neutral"),
                ((80, 130, 200), "Low"),
            ]
        
        draw.text((x, y), "Signal Strength: ", fill=(255, 255, 255), font=font)
        x += 160
        
        for color, label in items:
            draw.rectangle([x, y, x + 25, y + 25], fill=color)
            draw.text((x + 32, y), label, fill=(255, 255, 255), font=font)
            x += 150
    
    def create_comparison(
        self,
        watermarked_text: str,
        clean_text: str,
        output_dir: str,
        prefix: str = "synthid",
    ) -> dict:
        """Create all visualizations and return paths + statistics."""
        os.makedirs(output_dir, exist_ok=True)
        
        watermarked_path = os.path.join(output_dir, f"{prefix}_watermarked.png")
        clean_path = os.path.join(output_dir, f"{prefix}_clean.png")
        comparison_path = os.path.join(output_dir, f"{prefix}_comparison.png")
        
        print("\n📊 Analyzing watermarked text...")
        _, wm_score = self.create_visualization(
            watermarked_text,
            watermarked_path,
            is_watermarked=True,
            title="BEFORE: Watermarked Text (SynthID Signal Detected)"
        )
        
        print("\n📊 Analyzing clean text...")
        _, clean_score = self.create_visualization(
            clean_text,
            clean_path,
            is_watermarked=False,
            title="AFTER: Cleaned Text (Watermark Removed)"
        )
        
        # Create stacked comparison
        img1 = Image.open(watermarked_path)
        img2 = Image.open(clean_path)
        
        gap = 30
        total_height = img1.height + img2.height + gap
        max_width = max(img1.width, img2.width)
        
        comparison = Image.new('RGB', (max_width, total_height), (60, 100, 160))
        comparison.paste(img1, (0, 0))
        comparison.paste(img2, (0, img1.height + gap))
        
        comparison.save(comparison_path, quality=95)
        print(f"\n📊 Saved comparison: {comparison_path}")
        
        # Print summary
        reduction = ((wm_score - clean_score) / (wm_score - 0.5)) * 100 if wm_score > 0.5 else 0
        print(f"\n{'='*60}")
        print("WATERMARK REMOVAL SUMMARY")
        print(f"{'='*60}")
        print(f"Watermarked text mean G-value: {wm_score:.4f}")
        print(f"Cleaned text mean G-value:     {clean_score:.4f}")
        print(f"Signal reduction:              {reduction:.1f}%")
        print(f"{'='*60}")
        
        return {
            'watermarked_path': watermarked_path,
            'clean_path': clean_path,
            'comparison_path': comparison_path,
            'watermarked_score': wm_score,
            'clean_score': clean_score,
            'reduction_percent': reduction,
        }


def main():
    parser = argparse.ArgumentParser(
        description="Visualize SynthID watermark strength per word"
    )
    parser.add_argument('--watermarked', '-w', type=str, required=True,
                        help='Path to watermarked text file')
    parser.add_argument('--clean', '-c', type=str, required=True,
                        help='Path to clean text file')
    parser.add_argument('--output', '-o', type=str, default='./visualizations',
                        help='Output directory for images')
    parser.add_argument('--prefix', '-p', type=str, default='synthid',
                        help='Prefix for output filenames')
    
    args = parser.parse_args()
    
    with open(args.watermarked, 'r') as f:
        watermarked_text = f.read().strip()
    
    with open(args.clean, 'r') as f:
        clean_text = f.read().strip()
    
    visualizer = EnhancedWatermarkVisualizer()
    results = visualizer.create_comparison(
        watermarked_text,
        clean_text,
        args.output,
        args.prefix
    )
    
    print("\n✅ Visualization complete!")
    print(f"   📁 Output directory: {args.output}")


if __name__ == '__main__':
    main()

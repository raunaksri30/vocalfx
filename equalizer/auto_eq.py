"""
AudioFX Studio — Auto EQ Pipeline
Full pipeline: Audio → Feature Extraction → Genre Classification → EQ Preset → Apply Filters
"""

import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import SAMPLE_RATE
from equalizer.feature_extractor import extract_features
from equalizer.genre_classifier import predict_genre, load_genre_model
from equalizer.eq_presets import get_preset
from equalizer.dsp_filters import apply_eq


def auto_equalize(audio: np.ndarray, sr: int = SAMPLE_RATE,
                   custom_gains: list = None, genre_override: str = None) -> dict:
    """
    Full auto-equalization pipeline.
    
    Pipeline:
    1. Classify genre (or use override)
    2. Get EQ preset for detected genre
    3. Apply parametric EQ filters
    
    Args:
        audio: Input audio signal
        sr: Sample rate
        custom_gains: Override EQ gains (skips genre classification)
        genre_override: Force a specific genre (skips classification)
    
    Returns:
        {
            "audio": np.ndarray,          # Equalized audio
            "genre": str,                 # Detected/overridden genre
            "confidence": float,          # Classification confidence
            "all_scores": dict,           # All genre probabilities
            "preset": dict,              # Applied EQ preset
            "gains": list,               # Applied gain values
        }
    """
    result = {}
    
    # Step 1: Determine genre & EQ settings
    if custom_gains is not None:
        # User-provided custom EQ
        gains = custom_gains
        result["genre"] = "custom"
        result["confidence"] = 1.0
        result["all_scores"] = {}
        preset = {"name": "Custom", "description": "User-defined EQ settings", "gains": gains}
    
    elif genre_override is not None:
        # Manual genre selection
        preset = get_preset(genre_override)
        gains = preset["gains"]
        result["genre"] = genre_override
        result["confidence"] = 1.0
        result["all_scores"] = {}
    
    else:
        # Auto-detect genre using CNN
        genre_result = predict_genre(audio, sr)
        result["genre"] = genre_result["genre"]
        result["confidence"] = genre_result["confidence"]
        result["all_scores"] = genre_result["all_scores"]
        
        preset = get_preset(genre_result["genre"])
        gains = preset["gains"]
    
    # Step 2: Apply EQ
    equalized = apply_eq(audio, sr, gains)
    
    result["audio"] = equalized
    result["preset"] = preset
    result["gains"] = gains
    
    return result


def analyze_audio(audio: np.ndarray, sr: int = SAMPLE_RATE) -> dict:
    """
    Analyze audio and provide detailed feature breakdown.
    Useful for the UI to show audio characteristics.
    
    Returns:
        {
            "genre_prediction": dict,
            "features": {
                "tempo": float,
                "brightness": float,     # spectral centroid (normalized)
                "energy": float,         # RMS energy (normalized)
                "noisiness": float,      # zero crossing rate (normalized)
            },
            "recommended_preset": dict,
        }
    """
    # Genre prediction
    genre_result = predict_genre(audio, sr)
    
    # Extract features for analysis
    features = extract_features(audio, sr)
    
    # Compute normalized summary metrics
    brightness = float(np.mean(features["spectral_centroid"])) / (sr / 2)  # 0-1
    energy = float(np.mean(features["rms"]))
    noisiness = float(np.mean(features["zero_crossing_rate"]))
    
    # Get recommended preset
    preset = get_preset(genre_result["genre"])
    
    return {
        "genre_prediction": genre_result,
        "features": {
            "tempo": features["tempo"],
            "brightness": round(brightness, 3),
            "energy": round(energy, 4),
            "noisiness": round(noisiness, 4),
        },
        "recommended_preset": preset,
    }

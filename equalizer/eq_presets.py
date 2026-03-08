"""
AudioFX Studio — Genre-to-EQ Preset Mappings
Maps detected music genres to optimal 10-band EQ gain settings.
Based on standard audio engineering practices.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EQ_BANDS

# ─── EQ Presets (dB gains for each band) ──────────────────────────
# Bands: 32Hz, 64Hz, 125Hz, 250Hz, 500Hz, 1kHz, 2kHz, 4kHz, 8kHz, 16kHz

EQ_PRESETS = {
    "blues": {
        "name": "Blues",
        "description": "Warm mids, slight bass boost, smooth highs",
        "gains": [2.0, 3.0, 2.0, 1.0, 0.0, 1.0, 2.0, 1.5, 0.0, -1.0],
    },
    "classical": {
        "name": "Classical",
        "description": "Flat response with sparkly highs for detail",
        "gains": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 2.0, 3.0],
    },
    "country": {
        "name": "Country",
        "description": "Bright top end, present mids for vocals & guitars",
        "gains": [1.0, 1.5, 1.0, 0.5, 0.0, 1.5, 2.5, 3.0, 2.0, 1.0],
    },
    "disco": {
        "name": "Disco",
        "description": "Heavy bass, scooped mids, bright highs",
        "gains": [4.0, 5.0, 3.0, 0.0, -2.0, -1.0, 0.0, 2.0, 3.5, 4.0],
    },
    "hiphop": {
        "name": "Hip-Hop",
        "description": "Deep bass boost, clear vocals, crispy highs",
        "gains": [5.0, 5.5, 4.0, 1.0, 0.0, 1.0, 1.5, 2.0, 3.0, 2.0],
    },
    "jazz": {
        "name": "Jazz",
        "description": "Warm bass, smooth mids, rolled-off highs",
        "gains": [3.0, 2.5, 1.5, 1.0, 0.0, 0.5, 1.0, 0.5, -0.5, -1.0],
    },
    "metal": {
        "name": "Metal",
        "description": "Heavy bass, scooped mids, aggressive highs",
        "gains": [4.5, 4.0, 2.0, -1.0, -3.0, -2.0, 1.0, 3.5, 4.0, 3.0],
    },
    "pop": {
        "name": "Pop",
        "description": "Punchy bass, vocal presence, airy highs",
        "gains": [2.0, 3.0, 1.5, 0.0, -1.0, 1.0, 2.5, 3.0, 2.0, 1.0],
    },
    "reggae": {
        "name": "Reggae",
        "description": "Deep bass, recessed highs, mid-forward",
        "gains": [5.0, 4.5, 3.0, 1.0, 0.0, 0.5, 0.0, -0.5, -1.0, -1.5],
    },
    "rock": {
        "name": "Rock",
        "description": "Punchy low end, present mids, clear highs",
        "gains": [3.5, 3.0, 1.5, 0.0, -1.0, 0.0, 2.0, 3.0, 2.5, 1.5],
    },
    # ─── Additional non-genre presets ─────────────────────────────
    "flat": {
        "name": "Flat",
        "description": "No EQ applied — flat response",
        "gains": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    "vocal_boost": {
        "name": "Vocal Boost",
        "description": "Enhanced vocal presence and clarity",
        "gains": [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 3.5, 2.0, 1.0, 0.0],
    },
    "bass_boost": {
        "name": "Bass Boost",
        "description": "Heavy low-end enhancement",
        "gains": [6.0, 5.5, 4.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    "treble_boost": {
        "name": "Treble Boost",
        "description": "Enhanced clarity and brightness",
        "gains": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.5, 5.0, 5.5],
    },
}


def get_preset(genre: str) -> dict:
    """
    Get EQ preset for a given genre.
    
    Args:
        genre: Genre name (lowercase)
    
    Returns:
        {"name": str, "description": str, "gains": list, "bands": list}
    """
    genre = genre.lower()
    
    if genre in EQ_PRESETS:
        preset = EQ_PRESETS[genre].copy()
        preset["bands"] = EQ_BANDS
        return preset
    else:
        # Return flat preset as fallback
        preset = EQ_PRESETS["flat"].copy()
        preset["bands"] = EQ_BANDS
        return preset


def get_all_preset_names() -> list:
    """Get list of all available preset names."""
    return list(EQ_PRESETS.keys())


def get_genre_presets_only() -> list:
    """Get list of genre-based presets only (excludes utility presets)."""
    from config import GENRE_LABELS
    return [g for g in GENRE_LABELS if g in EQ_PRESETS]

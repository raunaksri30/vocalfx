"""
AudioFX Studio — Demucs Wrapper
Wraps Meta's Demucs model for production-quality source separation.
Separates audio into: vocals, drums, bass, other.
"""

import os
import sys
import torch
import numpy as np
import tempfile
import subprocess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SAMPLE_RATE


def check_demucs_available():
    """Check if demucs is installed."""
    try:
        import demucs
        return True
    except ImportError:
        return False


def separate_with_demucs(audio_path: str, output_dir: str = None,
                          model_name: str = "htdemucs") -> dict:
    """
    Separate audio tracks using Meta's Demucs.
    
    Args:
        audio_path: Path to input audio file
        output_dir: Directory to save separated tracks (uses temp dir if None)
        model_name: Demucs model variant ('htdemucs', 'htdemucs_ft', 'mdx_extra')
    
    Returns:
        Dictionary with stem names as keys and file paths as values:
        {"vocals": path, "drums": path, "bass": path, "other": path}
    """
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="audiofx_demucs_")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Run demucs via command line for reliability
    cmd = [
        sys.executable, "-m", "demucs",
        "--out", output_dir,
        "--name", model_name,
        "--two-stems", "vocals",  # Split into vocals + accompaniment
        audio_path
    ]
    
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=300
        )
        
        if result.returncode != 0:
            raise RuntimeError(f"Demucs failed: {result.stderr}")
    except FileNotFoundError:
        raise RuntimeError("Demucs is not installed. Run: pip install demucs")
    
    # Find output files
    audio_name = os.path.splitext(os.path.basename(audio_path))[0]
    stems_dir = os.path.join(output_dir, model_name, audio_name)
    
    stems = {}
    stem_names = ["vocals", "no_vocals"]
    
    for stem in stem_names:
        stem_path = os.path.join(stems_dir, f"{stem}.wav")
        if os.path.exists(stem_path):
            stems[stem] = stem_path
    
    # If no two-stem output, look for 4-stem output
    if not stems:
        for stem in ["vocals", "drums", "bass", "other"]:
            stem_path = os.path.join(stems_dir, f"{stem}.wav")
            if os.path.exists(stem_path):
                stems[stem] = stem_path
    
    if not stems:
        raise RuntimeError(f"No output stems found in {stems_dir}")
    
    return stems


def separate_with_demucs_api(audio_path: str) -> dict:
    """
    Separate using Demucs Python API (alternative to CLI).
    
    Returns:
        Dictionary with stem names as keys and numpy arrays as values.
    """
    try:
        from demucs.pretrained import get_model
        from demucs.apply import apply_model
        import torchaudio
    except ImportError:
        raise RuntimeError("Demucs is not installed. Run: pip install demucs")
    
    # Load model
    model = get_model("htdemucs")
    model.eval()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    
    # Load audio
    waveform, sr = torchaudio.load(audio_path)
    
    # Resample if needed
    if sr != model.samplerate:
        resampler = torchaudio.transforms.Resample(sr, model.samplerate)
        waveform = resampler(waveform)
    
    # Ensure stereo
    if waveform.shape[0] == 1:
        waveform = waveform.repeat(2, 1)
    
    # Add batch dimension
    waveform = waveform.unsqueeze(0).to(device)
    
    # Apply model
    with torch.no_grad():
        sources = apply_model(model, waveform, device=device)
    
    # sources shape: (batch, n_sources, channels, time)
    sources = sources.squeeze(0).cpu().numpy()
    
    stem_names = model.sources  # e.g., ['drums', 'bass', 'other', 'vocals']
    
    result = {}
    for i, name in enumerate(stem_names):
        # Convert to mono by averaging channels
        result[name] = np.mean(sources[i], axis=0)
    
    return result

"""
AudioFX Studio — Separation Pipeline
Unified interface for vocal separation using either U-Net or Demucs.
"""

import os
import sys
import numpy as np
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import SAMPLE_RATE, N_FFT, HOP_LENGTH, UNET_MODEL_PATH
from core.audio_utils import (
    load_audio, save_audio, compute_stft, compute_istft,
    get_magnitude_phase, reconstruct_from_mag_phase, normalize_audio
)


def separate_with_unet(audio_path: str) -> dict:
    """
    Separate vocals using the custom U-Net model.
    
    Pipeline:
    1. Load audio → STFT → Magnitude + Phase
    2. Feed magnitude spectrogram to U-Net → Get vocal mask
    3. Apply mask → iSTFT → Vocal audio
    4. Subtract vocals from mix → Instrumental
    
    Returns:
        {"vocals": np.array, "accompaniment": np.array, "sr": int}
    """
    import torch
    from separator.unet_model import UNet, predict_mask, create_unet
    
    # Load audio
    audio, sr = load_audio(audio_path, sr=SAMPLE_RATE)
    
    # Compute STFT
    stft_matrix = compute_stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)
    magnitude, phase = get_magnitude_phase(stft_matrix)
    
    # Normalize magnitude for model input
    max_mag = np.max(magnitude)
    mag_normalized = magnitude / (max_mag + 1e-8)
    
    # Load or create model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = create_unet(device=device)
    
    # Load pre-trained weights if available
    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), UNET_MODEL_PATH)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print("[INFO] No pre-trained U-Net weights found. Using random initialization.")
        print(f"       Expected at: {model_path}")
        print("       The separation quality will be limited without training.")
    
    # Predict vocal mask
    vocal_mask = predict_mask(model, mag_normalized, device=device)
    
    # Apply mask to get vocals
    vocal_magnitude = magnitude * vocal_mask
    vocal_stft = reconstruct_from_mag_phase(vocal_magnitude, phase)
    vocals = compute_istft(vocal_stft, hop_length=HOP_LENGTH)
    
    # Get accompaniment by subtracting
    instrument_mask = 1.0 - vocal_mask
    instrument_magnitude = magnitude * instrument_mask
    instrument_stft = reconstruct_from_mag_phase(instrument_magnitude, phase)
    accompaniment = compute_istft(instrument_stft, hop_length=HOP_LENGTH)
    
    # Normalize outputs
    vocals = normalize_audio(vocals)
    accompaniment = normalize_audio(accompaniment)
    
    return {
        "vocals": vocals,
        "accompaniment": accompaniment,
        "sr": sr
    }


def separate_with_demucs_method(audio_path: str) -> dict:
    """
    Separate vocals using Meta's Demucs Python API directly.
    
    Returns:
        {"vocals": np.array, "accompaniment": np.array, "sr": int}
    """
    import torch
    import librosa
    
    try:
        from demucs.pretrained import get_model
        from demucs.apply import apply_model
    except ImportError:
        raise RuntimeError(
            "Demucs is not installed. Install it with:\n"
            "  pip install demucs\n"
        )
    
    # Load pre-trained model
    print("[INFO] Loading Demucs model...")
    model = get_model("htdemucs")
    model.eval()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    
    # Load audio with librosa (reliable on Windows)
    print(f"[INFO] Loading audio from {audio_path}")
    audio_np, sr = librosa.load(audio_path, sr=model.samplerate, mono=False)
    
    # Ensure 2D array (channels, time)
    if audio_np.ndim == 1:
        audio_np = np.stack([audio_np, audio_np])  # mono → stereo
    elif audio_np.shape[0] > 2:
        audio_np = audio_np[:2]
    
    # Convert to torch tensor and add batch dimension
    waveform = torch.tensor(audio_np, dtype=torch.float32).unsqueeze(0).to(device)
    
    # Apply model
    print("[INFO] Running Demucs separation...")
    with torch.no_grad():
        sources = apply_model(model, waveform, device=device)
    
    # sources shape: (batch, n_sources, channels, time)
    sources = sources.squeeze(0).cpu().numpy()
    
    # Find vocal and other stem indices
    stem_names = model.sources  # e.g. ['drums', 'bass', 'other', 'vocals']
    print(f"[INFO] Available stems: {stem_names}")
    
    result = {"sr": SAMPLE_RATE}
    
    vocal_idx = stem_names.index("vocals") if "vocals" in stem_names else -1
    
    if vocal_idx >= 0:
        # Get vocals (average channels to mono)
        vocals_stereo = sources[vocal_idx]
        result["vocals"] = np.mean(vocals_stereo, axis=0).astype(np.float32)
        
        # Get accompaniment (sum all non-vocal stems, then average to mono)
        accompaniment = np.zeros_like(sources[0])
        for i, name in enumerate(stem_names):
            if name != "vocals":
                accompaniment += sources[i]
        result["accompaniment"] = normalize_audio(
            np.mean(accompaniment, axis=0).astype(np.float32)
        )
    
    # Resample to our target sample rate if different
    if model.samplerate != SAMPLE_RATE:
        import librosa
        if "vocals" in result:
            result["vocals"] = librosa.resample(result["vocals"], orig_sr=model.samplerate, target_sr=SAMPLE_RATE)
        if "accompaniment" in result:
            result["accompaniment"] = librosa.resample(result["accompaniment"], orig_sr=model.samplerate, target_sr=SAMPLE_RATE)
    
    print("[INFO] Demucs separation complete!")
    return result


def run_separation(audio_path: str, method: str = "demucs") -> dict:
    """
    Run vocal separation using specified method.
    
    Args:
        audio_path: Path to audio file
        method: "demucs" or "unet"
    
    Returns:
        {
            "vocals": np.ndarray,
            "accompaniment": np.ndarray,
            "sr": int,
            "method": str
        }
    """
    if method == "demucs":
        try:
            result = separate_with_demucs_method(audio_path)
        except RuntimeError as e:
            print(f"[WARNING] Demucs failed: {e}")
            print("[INFO] Falling back to U-Net method...")
            result = separate_with_unet(audio_path)
            method = "unet (fallback)"
    elif method == "unet":
        result = separate_with_unet(audio_path)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'demucs' or 'unet'.")
    
    result["method"] = method
    return result

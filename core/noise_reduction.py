"""
🔇 Noise Reduction Module
Uses spectral gating to remove background noise from audio.
"""

import numpy as np
import noisereduce as nr
from config import SAMPLE_RATE


def reduce_noise(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    noise_clip: np.ndarray = None,
    strength: float = 1.0,
    stationary: bool = False,
) -> dict:
    """
    Remove background noise from audio using spectral gating.
    
    Args:
        audio: Input audio signal (1D numpy array)
        sr: Sample rate
        noise_clip: Optional noise-only segment for better noise profiling.
                    If None, noise profile is estimated from the full audio.
        strength: Noise reduction strength (0.0 = none, 1.0 = normal, 2.0 = aggressive)
        stationary: If True, assumes noise is stationary (constant hum/hiss).
                    If False, handles non-stationary noise (varying background).
    
    Returns:
        dict with keys:
            - "audio": Denoised audio (np.ndarray)
            - "noise_profile": Estimated noise (np.ndarray)
            - "reduction_db": Estimated noise reduction in dB
            - "settings": Dict of settings used
    """
    # Adjust prop_decrease based on strength (0.0 to 1.0 range for noisereduce)
    prop_decrease = min(max(strength, 0.0), 1.0)
    
    # Apply noise reduction
    denoised = nr.reduce_noise(
        y=audio,
        sr=sr,
        y_noise=noise_clip,
        prop_decrease=prop_decrease,
        stationary=stationary,
        n_fft=2048,
        hop_length=512,
    )
    
    # Calculate noise profile (difference between original and denoised)
    noise_profile = audio - denoised
    
    # Estimate reduction in dB
    original_power = np.mean(audio ** 2) + 1e-10
    noise_power = np.mean(noise_profile ** 2) + 1e-10
    reduction_db = 10 * np.log10(original_power / noise_power)
    
    return {
        "audio": denoised.astype(np.float32),
        "noise_profile": noise_profile.astype(np.float32),
        "reduction_db": float(reduction_db),
        "settings": {
            "strength": strength,
            "stationary": stationary,
            "has_noise_clip": noise_clip is not None,
        }
    }


def adaptive_denoise(audio: np.ndarray, sr: int = SAMPLE_RATE) -> dict:
    """
    Smart denoising — automatically detects noise level and applies
    appropriate reduction.
    
    Analyzes the quietest segments of audio to estimate the noise floor,
    then applies noise reduction calibrated to the detected noise level.
    """
    # Find the quietest segment (likely noise-only)
    frame_length = int(0.5 * sr)  # 500ms frames
    hop = frame_length // 2
    
    min_energy = float("inf")
    noise_start = 0
    
    for i in range(0, len(audio) - frame_length, hop):
        frame = audio[i : i + frame_length]
        energy = np.mean(frame ** 2)
        if energy < min_energy and energy > 1e-10:  # skip silence
            min_energy = energy
            noise_start = i
    
    # Extract noise clip from quietest segment
    noise_clip = audio[noise_start : noise_start + frame_length]
    
    # Determine strength based on SNR
    signal_power = np.mean(audio ** 2) + 1e-10
    noise_power = min_energy + 1e-10
    snr = 10 * np.log10(signal_power / noise_power)
    
    # Lower SNR = more aggressive denoising
    if snr < 5:
        strength = 1.0  # Very noisy
        mode = "aggressive"
    elif snr < 15:
        strength = 0.7  # Moderately noisy
        mode = "moderate"
    else:
        strength = 0.4  # Clean-ish audio
        mode = "gentle"
    
    result = reduce_noise(audio, sr, noise_clip=noise_clip, strength=strength)
    result["snr_db"] = float(snr)
    result["mode"] = mode
    
    return result

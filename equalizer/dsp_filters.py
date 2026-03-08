"""
AudioFX Studio — DSP Parametric EQ Filters
Implements biquad IIR peaking EQ filters for audio equalization.
This is the pure DSP core — no ML involved.
"""

import numpy as np
from scipy.signal import sosfilt, butter
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EQ_BANDS, EQ_Q_FACTOR, SAMPLE_RATE


def design_peaking_eq(fc: float, gain_db: float, Q: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Design a single peaking (bell) EQ filter as a biquad.
    
    Peaking EQ boosts or cuts a band of frequencies around the center frequency.
    
    Args:
        fc: Center frequency (Hz)
        gain_db: Gain in decibels (positive = boost, negative = cut)
        Q: Quality factor (higher = narrower band)
        sr: Sample rate
    
    Returns:
        Second-order section (SOS) array [b0, b1, b2, a0, a1, a2]
    """
    if abs(gain_db) < 0.01:
        # No gain — return identity filter
        return np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    
    A = 10 ** (gain_db / 40.0)  # amplitude
    w0 = 2.0 * np.pi * fc / sr
    alpha = np.sin(w0) / (2.0 * Q)
    
    cos_w0 = np.cos(w0)
    
    # Peaking EQ coefficients (Audio EQ Cookbook by Robert Bristow-Johnson)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / A
    
    # Normalize by a0
    sos = np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])
    
    return sos


def design_lowshelf(fc: float, gain_db: float, Q: float = 0.707,
                     sr: int = SAMPLE_RATE) -> np.ndarray:
    """Design a low-shelf filter."""
    if abs(gain_db) < 0.01:
        return np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    
    A = 10 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * fc / sr
    alpha = np.sin(w0) / (2.0 * Q)
    cos_w0 = np.cos(w0)
    sqrt_A = np.sqrt(A)
    
    b0 = A * ((A + 1) - (A - 1) * cos_w0 + 2 * sqrt_A * alpha)
    b1 = 2 * A * ((A - 1) - (A + 1) * cos_w0)
    b2 = A * ((A + 1) - (A - 1) * cos_w0 - 2 * sqrt_A * alpha)
    a0 = (A + 1) + (A - 1) * cos_w0 + 2 * sqrt_A * alpha
    a1 = -2 * ((A - 1) + (A + 1) * cos_w0)
    a2 = (A + 1) + (A - 1) * cos_w0 - 2 * sqrt_A * alpha
    
    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])


def design_highshelf(fc: float, gain_db: float, Q: float = 0.707,
                      sr: int = SAMPLE_RATE) -> np.ndarray:
    """Design a high-shelf filter."""
    if abs(gain_db) < 0.01:
        return np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    
    A = 10 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * fc / sr
    alpha = np.sin(w0) / (2.0 * Q)
    cos_w0 = np.cos(w0)
    sqrt_A = np.sqrt(A)
    
    b0 = A * ((A + 1) + (A - 1) * cos_w0 + 2 * sqrt_A * alpha)
    b1 = -2 * A * ((A - 1) + (A + 1) * cos_w0)
    b2 = A * ((A + 1) + (A - 1) * cos_w0 - 2 * sqrt_A * alpha)
    a0 = (A + 1) - (A - 1) * cos_w0 + 2 * sqrt_A * alpha
    a1 = 2 * ((A - 1) - (A + 1) * cos_w0)
    a2 = (A + 1) - (A - 1) * cos_w0 - 2 * sqrt_A * alpha
    
    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])


def apply_eq(audio: np.ndarray, sr: int, gains: list,
             bands: list = None, Q: float = EQ_Q_FACTOR) -> np.ndarray:
    """
    Apply a 10-band parametric EQ to audio.
    
    Cascades peaking EQ filters for each band. The first band uses a low-shelf
    and the last band uses a high-shelf for more musical results.
    
    Args:
        audio: Input audio signal (1D numpy array)
        sr: Sample rate
        gains: List of gain values in dB for each band
        bands: List of center frequencies (uses EQ_BANDS if None)
        Q: Quality factor for peaking filters
    
    Returns:
        Equalized audio signal
    """
    if bands is None:
        bands = EQ_BANDS
    
    assert len(gains) == len(bands), \
        f"Number of gains ({len(gains)}) must match number of bands ({len(bands)})"
    
    output = audio.copy().astype(np.float64)
    
    for i, (fc, gain_db) in enumerate(zip(bands, gains)):
        if abs(gain_db) < 0.01:
            continue  # Skip bands with no gain
        
        # Use shelf filters for extreme bands, peaking for mid bands
        if i == 0:
            sos = design_lowshelf(fc, gain_db, Q=0.707, sr=sr)
        elif i == len(bands) - 1:
            sos = design_highshelf(fc, gain_db, Q=0.707, sr=sr)
        else:
            sos = design_peaking_eq(fc, gain_db, Q, sr)
        
        # Apply filter (SOS format: [b0, b1, b2, 1, a1, a2])
        sos_2d = sos.reshape(1, 6)
        output = sosfilt(sos_2d, output)
    
    # Prevent clipping
    max_val = np.max(np.abs(output))
    if max_val > 1.0:
        output = output / max_val
    
    return output.astype(np.float32)


def get_frequency_response(gains: list, bands: list = None,
                            Q: float = EQ_Q_FACTOR, sr: int = SAMPLE_RATE,
                            n_points: int = 1024) -> tuple:
    """
    Compute the combined frequency response of the EQ settings.
    
    Returns:
        (frequencies, magnitude_db) — arrays for plotting
    """
    from scipy.signal import sosfreqz
    
    if bands is None:
        bands = EQ_BANDS
    
    # Combine all filter SOSs
    all_sos = []
    for i, (fc, gain_db) in enumerate(zip(bands, gains)):
        if abs(gain_db) < 0.01:
            continue
        if i == 0:
            sos = design_lowshelf(fc, gain_db, Q=0.707, sr=sr)
        elif i == len(bands) - 1:
            sos = design_highshelf(fc, gain_db, Q=0.707, sr=sr)
        else:
            sos = design_peaking_eq(fc, gain_db, Q, sr)
        all_sos.append(sos)
    
    if not all_sos:
        freqs = np.linspace(20, sr / 2, n_points)
        return freqs, np.zeros(n_points)
    
    sos_matrix = np.array(all_sos).reshape(-1, 6)
    
    w, h = sosfreqz(sos_matrix, worN=n_points, fs=sr)
    magnitude_db = 20 * np.log10(np.abs(h) + 1e-10)
    
    return w, magnitude_db

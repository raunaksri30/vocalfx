"""
AudioFX Studio — Audio Visualization Utilities
Generates waveform, spectrogram, and EQ curve plots for Streamlit.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import librosa
import librosa.display
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SAMPLE_RATE, N_FFT, HOP_LENGTH, EQ_BANDS

# Use non-interactive backend for Streamlit compatibility
matplotlib.use("Agg")

# ─── Dark theme for all plots ─────────────────────────────────────
PLOT_STYLE = {
    "figure.facecolor": "#0E1117",
    "axes.facecolor": "#1A1D23",
    "axes.edgecolor": "#3A3F4B",
    "axes.labelcolor": "#FAFAFA",
    "text.color": "#FAFAFA",
    "xtick.color": "#AAAAAA",
    "ytick.color": "#AAAAAA",
    "grid.color": "#2A2D35",
}


def _apply_style():
    """Apply dark theme to matplotlib."""
    for key, val in PLOT_STYLE.items():
        plt.rcParams[key] = val


def plot_waveform(audio: np.ndarray, sr: int = SAMPLE_RATE, title: str = "Waveform",
                  color: str = "#00D4FF") -> plt.Figure:
    """
    Plot time-domain waveform of audio signal.
    
    Returns:
        matplotlib Figure object
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(12, 3))
    
    times = np.linspace(0, len(audio) / sr, num=len(audio))
    ax.plot(times, audio, color=color, linewidth=0.5, alpha=0.85)
    ax.fill_between(times, audio, alpha=0.15, color=color)
    
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlim(0, len(audio) / sr)
    ax.set_ylim(-1.1, 1.1)
    ax.grid(True, alpha=0.2)
    
    fig.tight_layout()
    return fig


def plot_spectrogram(audio: np.ndarray, sr: int = SAMPLE_RATE,
                     title: str = "Mel Spectrogram", cmap: str = "magma") -> plt.Figure:
    """
    Plot Mel spectrogram of audio signal.
    
    Returns:
        matplotlib Figure object
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(12, 4))
    
    mel_spec = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=128
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    img = librosa.display.specshow(
        mel_spec_db, sr=sr, hop_length=HOP_LENGTH,
        x_axis="time", y_axis="mel", ax=ax, cmap=cmap
    )
    
    cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB", pad=0.02)
    cbar.ax.yaxis.set_tick_params(color="#AAAAAA")
    cbar.outline.set_edgecolor("#3A3F4B")
    
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    
    fig.tight_layout()
    return fig


def plot_eq_curve(gains: list, freqs: list = None, title: str = "EQ Curve") -> plt.Figure:
    """
    Plot equalizer frequency response curve.
    
    Args:
        gains: List of gain values in dB for each band
        freqs: List of center frequencies (uses EQ_BANDS from config if None)
        title: Plot title
    
    Returns:
        matplotlib Figure object
    """
    _apply_style()
    
    if freqs is None:
        freqs = EQ_BANDS
    
    fig, ax = plt.subplots(figsize=(10, 4))
    
    # Interpolate for smooth curve
    from scipy.interpolate import make_interp_spline
    
    log_freqs = np.log10(freqs)
    log_freqs_smooth = np.linspace(log_freqs[0], log_freqs[-1], 300)
    
    try:
        spline = make_interp_spline(log_freqs, gains, k=3)
        gains_smooth = spline(log_freqs_smooth)
    except Exception:
        # Fallback to linear interpolation
        gains_smooth = np.interp(log_freqs_smooth, log_freqs, gains)
    
    freqs_smooth = 10 ** log_freqs_smooth
    
    # Fill regions
    ax.fill_between(freqs_smooth, 0, gains_smooth,
                     where=np.array(gains_smooth) >= 0,
                     alpha=0.25, color="#00FF88", interpolate=True)
    ax.fill_between(freqs_smooth, 0, gains_smooth,
                     where=np.array(gains_smooth) < 0,
                     alpha=0.25, color="#FF4466", interpolate=True)
    
    # Main curve
    ax.plot(freqs_smooth, gains_smooth, color="#00D4FF", linewidth=2.5, zorder=5)
    
    # Band markers
    ax.scatter(freqs, gains, color="#FFFFFF", s=60, zorder=10, edgecolors="#00D4FF", linewidths=2)
    
    # Annotate gains
    for f, g in zip(freqs, gains):
        offset = 8 if g >= 0 else -14
        ax.annotate(f"{g:+.1f} dB", (f, g), fontsize=8,
                     ha="center", va="bottom" if g >= 0 else "top",
                     color="#FAFAFA", fontweight="bold",
                     xytext=(0, offset), textcoords="offset points")
    
    ax.set_xscale("log")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Gain (dB)")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.axhline(y=0, color="#666666", linewidth=1, linestyle="--")
    ax.set_xlim(20, 20000)
    ax.set_ylim(-15, 15)
    ax.grid(True, alpha=0.2)
    
    # Custom x-tick labels
    ax.set_xticks(freqs)
    ax.set_xticklabels([f"{f}Hz" if f < 1000 else f"{f // 1000}kHz" for f in freqs],
                        rotation=45, fontsize=8)
    
    fig.tight_layout()
    return fig


def plot_comparison(audio_before: np.ndarray, audio_after: np.ndarray,
                    sr: int = SAMPLE_RATE, title_before: str = "Before",
                    title_after: str = "After") -> plt.Figure:
    """
    Plot before/after spectrogram comparison.
    
    Returns:
        matplotlib Figure with two subplots
    """
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
    
    # Before
    mel_before = librosa.feature.melspectrogram(y=audio_before, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mel_before_db = librosa.power_to_db(mel_before, ref=np.max)
    librosa.display.specshow(mel_before_db, sr=sr, hop_length=HOP_LENGTH,
                              x_axis="time", y_axis="mel", ax=ax1, cmap="magma")
    ax1.set_title(title_before, fontsize=12, fontweight="bold")
    
    # After
    mel_after = librosa.feature.melspectrogram(y=audio_after, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mel_after_db = librosa.power_to_db(mel_after, ref=np.max)
    img = librosa.display.specshow(mel_after_db, sr=sr, hop_length=HOP_LENGTH,
                                    x_axis="time", y_axis="mel", ax=ax2, cmap="magma")
    ax2.set_title(title_after, fontsize=12, fontweight="bold")
    
    fig.colorbar(img, ax=[ax1, ax2], format="%+2.0f dB", pad=0.02, shrink=0.9)
    fig.tight_layout()
    return fig

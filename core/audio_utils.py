"""
AudioFX Studio — Core Audio Utilities
Handles audio I/O, STFT/iSTFT, and preprocessing helpers.
"""

import numpy as np
import librosa
import soundfile as sf
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SAMPLE_RATE, N_FFT, HOP_LENGTH, WIN_LENGTH, AUDIO_DURATION


def load_audio(path: str, sr: int = SAMPLE_RATE, duration: float = None, mono: bool = True) -> tuple:
    """
    Load an audio file and resample to target sample rate.
    
    Args:
        path: Path to audio file
        sr: Target sample rate
        duration: Max duration in seconds (None = full length)
        mono: Convert to mono if True
    
    Returns:
        (audio_array, sample_rate)
    """
    if duration is None:
        duration = AUDIO_DURATION
    
    y, loaded_sr = librosa.load(path, sr=sr, duration=duration, mono=mono)
    return y, sr


def save_audio(audio: np.ndarray, path: str, sr: int = SAMPLE_RATE):
    """Save audio array to WAV file (16-bit PCM for compatibility)."""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    # Clip to [-1, 1] range before saving as 16-bit PCM
    audio_clipped = np.clip(audio, -1.0, 1.0)
    sf.write(path, audio_clipped, sr, subtype='PCM_16')


def compute_stft(audio: np.ndarray, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH,
                 win_length: int = WIN_LENGTH) -> np.ndarray:
    """
    Compute Short-Time Fourier Transform.
    
    Returns:
        Complex STFT matrix (n_freq_bins x n_frames)
    """
    stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length, win_length=win_length)
    return stft


def compute_istft(stft_matrix: np.ndarray, hop_length: int = HOP_LENGTH,
                  win_length: int = WIN_LENGTH) -> np.ndarray:
    """
    Compute Inverse STFT to reconstruct audio from complex STFT matrix.
    
    Returns:
        Reconstructed audio signal
    """
    audio = librosa.istft(stft_matrix, hop_length=hop_length, win_length=win_length)
    return audio


def get_magnitude_phase(stft_matrix: np.ndarray) -> tuple:
    """
    Decompose complex STFT into magnitude and phase.
    
    Returns:
        (magnitude, phase)
    """
    magnitude = np.abs(stft_matrix)
    phase = np.angle(stft_matrix)
    return magnitude, phase


def reconstruct_from_mag_phase(magnitude: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Reconstruct complex STFT from magnitude and phase."""
    return magnitude * np.exp(1j * phase)


def audio_to_mel_spectrogram(audio: np.ndarray, sr: int = SAMPLE_RATE,
                              n_mels: int = 128, n_fft: int = N_FFT,
                              hop_length: int = HOP_LENGTH) -> np.ndarray:
    """
    Convert audio signal to Mel spectrogram (in dB scale).
    
    Returns:
        Mel spectrogram in dB (n_mels x n_frames)
    """
    mel_spec = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    return mel_spec_db


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Normalize audio to [-1, 1] range."""
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        return audio / max_val
    return audio


def trim_silence(audio: np.ndarray, sr: int = SAMPLE_RATE, top_db: int = 30) -> np.ndarray:
    """Trim leading and trailing silence from audio."""
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    return trimmed


def get_audio_info(path: str) -> dict:
    """Get basic info about an audio file."""
    info = sf.info(path)
    return {
        "duration": info.duration,
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "format": info.format,
        "subtype": info.subtype,
        "frames": info.frames,
    }

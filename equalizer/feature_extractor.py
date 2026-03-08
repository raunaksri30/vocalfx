"""
AudioFX Studio — Audio Feature Extractor
Extracts DSP features from audio for genre classification and analysis.
"""

import numpy as np
import librosa
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SAMPLE_RATE, N_FFT, HOP_LENGTH, N_MELS, N_MFCC


def extract_features(audio: np.ndarray, sr: int = SAMPLE_RATE) -> dict:
    """
    Extract a comprehensive set of audio features for analysis.
    
    Returns dict with:
        - mfcc: Mel-frequency cepstral coefficients (13 x T)
        - spectral_centroid: Center of mass of spectrum
        - spectral_bandwidth: Spread of spectrum
        - spectral_rolloff: Frequency below which 85% of energy is concentrated
        - spectral_contrast: Valley-to-peak ratio in each sub-band
        - zero_crossing_rate: Rate of sign changes
        - chroma: Chroma energy (12 pitch classes)
        - rms: Root mean square energy
        - tempo: Estimated tempo (BPM)
    """
    features = {}
    
    # MFCCs — timbral texture
    features["mfcc"] = librosa.feature.mfcc(
        y=audio, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    
    # Spectral Centroid — brightness
    features["spectral_centroid"] = librosa.feature.spectral_centroid(
        y=audio, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    
    # Spectral Bandwidth — spread
    features["spectral_bandwidth"] = librosa.feature.spectral_bandwidth(
        y=audio, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    
    # Spectral Rolloff — frequency concentration
    features["spectral_rolloff"] = librosa.feature.spectral_rolloff(
        y=audio, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    
    # Spectral Contrast — peaks vs valleys
    features["spectral_contrast"] = librosa.feature.spectral_contrast(
        y=audio, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    
    # Zero Crossing Rate — noisiness / percussiveness
    features["zero_crossing_rate"] = librosa.feature.zero_crossing_rate(
        y=audio, hop_length=HOP_LENGTH
    )
    
    # Chroma — pitch class distribution
    features["chroma"] = librosa.feature.chroma_stft(
        y=audio, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    
    # RMS Energy — loudness
    features["rms"] = librosa.feature.rms(y=audio, hop_length=HOP_LENGTH)
    
    # Tempo
    tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
    features["tempo"] = float(tempo) if np.isscalar(tempo) else float(tempo[0])
    
    return features


def extract_feature_vector(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Extract a flat feature vector for ML classification.
    Summarizes time-varying features with mean and std.
    
    Returns:
        1D numpy array of features (suitable for SVM, RF, etc.)
    """
    features = extract_features(audio, sr)
    
    feature_vector = []
    
    # For each time-varying feature, compute mean and std
    for key in ["mfcc", "spectral_centroid", "spectral_bandwidth",
                "spectral_rolloff", "spectral_contrast", "zero_crossing_rate",
                "chroma", "rms"]:
        feat = features[key]
        feature_vector.append(np.mean(feat, axis=1))
        feature_vector.append(np.std(feat, axis=1))
    
    # Add tempo
    feature_vector.append(np.array([features["tempo"]]))
    
    return np.concatenate(feature_vector)


def extract_mel_spectrogram_for_cnn(audio: np.ndarray, sr: int = SAMPLE_RATE,
                                      target_length: int = 130) -> np.ndarray:
    """
    Extract fixed-size Mel spectrogram for CNN input.
    
    Returns:
        Mel spectrogram (n_mels, target_length) normalized to [0, 1]
    """
    mel_spec = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    # Pad or truncate to fixed length
    if mel_spec_db.shape[1] < target_length:
        pad_width = target_length - mel_spec_db.shape[1]
        mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, pad_width)), mode="constant")
    else:
        mel_spec_db = mel_spec_db[:, :target_length]
    
    # Normalize to [0, 1]
    mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)
    
    return mel_spec_db

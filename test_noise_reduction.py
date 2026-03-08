"""Quick test for noise reduction module."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.noise_reduction import reduce_noise, adaptive_denoise
from core.audio_utils import load_audio, save_audio

print("Loading audio...")
audio, sr = load_audio("dataset/genres_original/pop/pop.00000.wav")
print(f"Audio shape: {audio.shape}, SR: {sr}")

print("\nRunning adaptive denoise...")
r = adaptive_denoise(audio, sr)
print(f"Mode: {r['mode']}")
print(f"SNR: {r['snr_db']:.1f} dB")
print(f"Reduction: {r['reduction_db']:.1f} dB")

save_audio(r["audio"], "samples/pop_denoised.wav", sr)
print("\nSaved: samples/pop_denoised.wav")
print("NOISE REDUCTION TEST PASSED!")

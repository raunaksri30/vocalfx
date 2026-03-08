"""Test script for vocal separation using Demucs."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from separator.separate import run_separation
from core.audio_utils import save_audio

print("Starting vocal separation on pop.00000.wav...")
result = run_separation(r"dataset\genres_original\pop\pop.00000.wav", method="demucs")

print(f"Method used: {result['method']}")
print(f"Vocals shape: {result['vocals'].shape}")
print(f"Accompaniment shape: {result['accompaniment'].shape}")

# Save outputs to samples folder
os.makedirs("samples", exist_ok=True)
save_audio(result["vocals"], r"samples\pop_vocals.wav", sr=result["sr"])
save_audio(result["accompaniment"], r"samples\pop_accompaniment.wav", sr=result["sr"])
print("Saved: samples/pop_vocals.wav")
print("Saved: samples/pop_accompaniment.wav")
print("DONE!")

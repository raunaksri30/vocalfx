"""
AudioFX Studio — Configuration & Constants
"""

# ─── Audio Settings ───────────────────────────────────────────────
SAMPLE_RATE = 22050
N_FFT = 2048
HOP_LENGTH = 512
WIN_LENGTH = 2048
N_MELS = 128
N_MFCC = 13
AUDIO_DURATION = 30  # seconds — max clip length for processing
MAX_FILE_SIZE_MB = 15

SUPPORTED_FORMATS = [".wav", ".mp3", ".flac", ".ogg", ".m4a"]

# ─── Genre Labels ─────────────────────────────────────────────────
GENRE_LABELS = [
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock"
]

# ─── EQ Band Center Frequencies (Hz) ─────────────────────────────
EQ_BANDS = [32, 64, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
EQ_Q_FACTOR = 1.41  # quality factor for peaking EQ filters

# ─── Model Paths ──────────────────────────────────────────────────
GENRE_MODEL_PATH = "models/genre_classifier.pth"
UNET_MODEL_PATH = "models/unet_separator.pth"

# ─── Separation Methods ──────────────────────────────────────────
SEPARATION_METHODS = ["demucs", "unet"]
DEFAULT_SEPARATION_METHOD = "demucs"

# ─── Streamlit UI ─────────────────────────────────────────────────
APP_TITLE = "🎧 AudioFX Studio"
APP_ICON = "🎧"
APP_DESCRIPTION = "AI-Powered Vocal Separation & Smart Equalizer"

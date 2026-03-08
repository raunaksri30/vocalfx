# 🎧 AudioFX Studio

**AI-Powered Vocal Separation & Smart Equalizer**

A Python ML + DSP project that combines deep learning with digital signal processing for professional audio manipulation — featuring a beautiful Flask web interface with a dark-themed, responsive UI.
//right now it is hosting it on localhost:8501 and streamlit is used for the web interface
---

## ✨ Features

### 🎤 Vocal Separation
- Isolate vocals from instrumental tracks using deep learning
- **Demucs** (Meta Research) — Production-quality, pre-trained source separation
- **Custom U-Net** — Encoder-decoder with skip connections for educational demonstration
- Download separated vocal and accompaniment tracks as WAV files
- Before/after spectrogram comparison

### 🎛️ AI Equalizer
- **Auto Mode** — ML-driven genre classification → automatic EQ optimization
- **Manual Mode** — Choose from 14 built-in genre & utility presets
- **Custom Mode** — Full 10-band parametric EQ with interactive sliders
- Biquad IIR filter implementation (peaking EQ, low-shelf, high-shelf)
- Real-time EQ frequency response curve visualization
- Genre confidence scores with color-coded bar charts
- Audio analysis metrics — Tempo, Brightness, Energy, Noisiness

### � Noise Reduction
- **Adaptive (Auto)** — AI-powered spectral gating with automatic noise profiling
- **Manual Control** — Adjustable strength slider & stationary noise toggle
- SNR measurement, reduction metrics, and denoising mode display
- Download denoised audio + extracted noise profile
- Before/after spectrogram comparison

### 📦 Batch Processing
- Upload and process multiple audio files at once
- Choose task: Vocal Separation, Noise Reduction, or AI Equalizer
- Progress tracking across all files
- Per-file results with individual download buttons

### �📊 Visualization
- Time-domain waveform plots
- Mel spectrogram heatmaps
- EQ frequency response curves with gain annotations
- Before/after audio comparison spectrograms
- All plots use a polished dark theme

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install torch torchaudio librosa soundfile numpy scipy matplotlib flask demucs noisereduce
```

### 2. Run the App

```bash
cd "c:\Users\HP\Downloads\python\python projects\vocalfx"
python app.py
```

The app opens at **http://127.0.0.1:5000**

### 3. (Optional) Train Genre Classifier

Download the [GTZAN Genre Collection](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification) (~1.2 GB, 1000 audio clips across 10 genres), then:

```python
from equalizer.genre_classifier import train_genre_classifier
train_genre_classifier("path/to/gtzan/genres_original")
```

> **Note:** Without training, the AI Equalizer still works via Manual Genre Select and Custom EQ Sliders. Only the auto-detect mode requires a trained model.

---

## 📁 Project Structure

```
vocalfx/
├── app.py                      # Flask web server & API routes
├── config.py                   # Configuration & constants
├── requirements.txt            # Dependencies
├── README.md
│
├── templates/                  # Jinja2 HTML templates
│   ├── base.html               # Base layout (nav, header, footer)
│   ├── home.html               # Landing page with feature cards
│   ├── separate.html           # Vocal separation page
│   ├── equalizer.html          # AI equalizer page
│   ├── noise_reduction.html    # Noise reduction page
│   ├── batch.html              # Batch processing page
│   └── about.html              # About & architecture page
│
├── static/                     # Static assets
│   ├── css/style.css           # Dark theme, gradients, animations
│   └── js/app.js               # AJAX uploads, progress bars, UI logic
│
├── core/
│   ├── audio_utils.py          # Audio I/O, STFT/iSTFT, Mel spectrogram
│   ├── noise_reduction.py      # Spectral gating & adaptive denoising
│   └── visualization.py        # Waveform, spectrogram, EQ curve plots
│
├── separator/
│   ├── unet_model.py           # Custom U-Net architecture (PyTorch)
│   ├── demucs_wrapper.py       # Meta Demucs integration (CLI + API)
│   └── separate.py             # Unified separation pipeline
│
├── equalizer/
│   ├── feature_extractor.py    # MFCC, spectral features, chroma
│   ├── genre_classifier.py     # CNN genre classifier + training pipeline
│   ├── eq_presets.py           # 14 genre & utility EQ presets
│   ├── dsp_filters.py         # Biquad IIR parametric EQ filters
│   └── auto_eq.py             # Full auto-equalization pipeline
│
├── models/                     # Saved model weights (.pth files)
└── samples/                    # Sample audio files for demo
```

---

## 🧠 DSP Concepts Used

| Concept | File | Description |
|---------|------|-------------|
| **STFT / iSTFT** | `core/audio_utils.py` | Time-frequency domain analysis & reconstruction |
| **Mel Spectrogram** | `core/audio_utils.py` | Perceptual frequency representation for ML input |
| **MFCC** | `equalizer/feature_extractor.py` | Timbral texture features (13 coefficients) |
| **Biquad IIR Filters** | `equalizer/dsp_filters.py` | Parametric EQ using Audio EQ Cookbook formulas |
| **Peaking EQ** | `equalizer/dsp_filters.py` | Bell-shaped boost/cut at center frequencies |
| **Shelf Filters** | `equalizer/dsp_filters.py` | Low-shelf and high-shelf for extreme bands |
| **Spectral Analysis** | `equalizer/feature_extractor.py` | Centroid, bandwidth, rolloff, contrast, ZCR |
| **Spectral Gating** | `core/noise_reduction.py` | Noise profile estimation & frequency-domain gating |

## 🤖 ML Concepts Used

| Concept | File | Description |
|---------|------|-------------|
| **U-Net** | `separator/unet_model.py` | Encoder-decoder with skip connections for mask prediction |
| **CNN** | `equalizer/genre_classifier.py` | 4-layer conv classifier on Mel spectrograms |
| **Soft Masking** | `separator/separate.py` | Sigmoid-based vocal/instrument separation |
| **Transfer Learning** | `separator/demucs_wrapper.py` | Pre-trained Demucs model from Meta Research |
| **Data Augmentation** | `equalizer/genre_classifier.py` | Training pipeline with 80/20 train/val split |

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────┐
│              Flask Web Server (Jinja2 + REST API)            │
│          (Upload → Process → Visualize → Download)           │
├─────────────────────────┬────────────────────────────────────┤
│    Vocal Separation      │           AI Equalizer             │
│                          │                                    │
│   ┌─────────────────┐   │   ┌──────────────────────────┐    │
│   │  Input Audio     │   │   │  Feature Extraction       │    │
│   │  (WAV/MP3/FLAC)  │   │   │  (MFCC, Spectral, Chroma)│    │
│   └────────┬────────┘   │   └────────────┬─────────────┘    │
│            │             │                │                   │
│   ┌────────▼────────┐   │   ┌────────────▼─────────────┐    │
│   │  STFT → Mag +   │   │   │  Genre Classifier (CNN)   │    │
│   │  Phase Decomp.  │   │   │  → 10 genres              │    │
│   └────────┬────────┘   │   └────────────┬─────────────┘    │
│            │             │                │                   │
│   ┌────────▼────────┐   │   ┌────────────▼─────────────┐    │
│   │  U-Net / Demucs  │   │   │  EQ Preset Lookup         │    │
│   │  → Soft Mask     │   │   │  (14 presets)             │    │
│   └────────┬────────┘   │   └────────────┬─────────────┘    │
│            │             │                │                   │
│   ┌────────▼────────┐   │   ┌────────────▼─────────────┐    │
│   │  Apply Mask +   │   │   │  Biquad IIR Filters       │    │
│   │  iSTFT Recon.   │   │   │  (10-band Parametric EQ)  │    │
│   └────────┬────────┘   │   └────────────┬─────────────┘    │
│            ▼             │                ▼                   │
│   Vocals + Accompaniment │        Equalized Audio            │
├─────────────────────────┴────────────────────────────────────┤
│                     Noise Reduction                           │
│           Spectral Gating + Adaptive Denoising               │
└──────────────────────────────────────────────────────────────┘
```

---

## 📦 Tech Stack

| Component | Technology |
|-----------|------------|
| **Language** | Python 3.8+ |
| **ML Framework** | PyTorch |
| **Audio Processing** | librosa, scipy.signal, soundfile |
| **Source Separation** | Custom U-Net + Meta Demucs |
| **Noise Reduction** | noisereduce, spectral gating |
| **Web Framework** | Flask (Jinja2 templates) |
| **Frontend** | HTML5, CSS3 (dark theme), Vanilla JS |
| **Visualization** | matplotlib |
| **Filter Design** | Audio EQ Cookbook (Robert Bristow-Johnson) |

---

## 📋 EQ Presets Available

| Genre Presets | Utility Presets |
|---------------|-----------------|
| Blues, Classical, Country | Flat (no EQ) |
| Disco, Hip-Hop, Jazz | Vocal Boost |
| Metal, Pop, Reggae, Rock | Bass Boost, Treble Boost |

---

## 🌐 API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| `GET` | `/` | Home page |
| `GET` | `/separate` | Vocal separation page |
| `POST` | `/api/separate` | Process audio separation |
| `GET` | `/equalizer` | AI equalizer page |
| `POST` | `/api/equalize` | Process audio equalization |
| `GET` | `/noise-reduction` | Noise reduction page |
| `POST` | `/api/denoise` | Process noise reduction |
| `GET` | `/batch` | Batch processing page |
| `POST` | `/api/batch` | Process multiple files |
| `GET` | `/about` | About & architecture page |
| `GET` | `/download/<filename>` | Download processed files |

---

## 📝 License

MIT License

"""
🎧 AudioFX Studio — AI-Powered Vocal Separation & Smart Equalizer
Main Streamlit Application
"""

import streamlit as st
import numpy as np
import os
import sys
import tempfile
import io

# Add project root to path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from config import (
    APP_TITLE, APP_DESCRIPTION, SAMPLE_RATE,
    GENRE_LABELS, EQ_BANDS, SUPPORTED_FORMATS, MAX_FILE_SIZE_MB
)
from core.audio_utils import load_audio, save_audio, normalize_audio, get_audio_info
from core.visualization import plot_waveform, plot_spectrogram, plot_eq_curve, plot_comparison

# ─── Page Config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="AudioFX Studio",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    
    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }
    
    /* Header */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.25);
    }
    .main-header h1 {
        color: white;
        font-size: 2.4rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: rgba(255,255,255,0.85);
        font-size: 1.1rem;
        margin: 0.5rem 0 0 0;
        font-weight: 400;
    }
    
    /* Cards */
    .feature-card {
        background: linear-gradient(145deg, #1a1d23 0%, #22262e 100%);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 1.8rem;
        margin: 0.75rem 0;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .feature-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(0,0,0,0.3);
    }
    .feature-card h3 {
        color: #00D4FF;
        font-size: 1.2rem;
        margin-bottom: 0.5rem;
    }
    .feature-card p {
        color: #AAAAAA;
        font-size: 0.95rem;
    }
    
    /* Status badges */
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .badge-success { background: rgba(0, 255, 136, 0.15); color: #00FF88; }
    .badge-info { background: rgba(0, 212, 255, 0.15); color: #00D4FF; }
    .badge-warning { background: rgba(255, 170, 0, 0.15); color: #FFAA00; }
    
    /* Genre bar */
    .genre-bar {
        background: rgba(255,255,255,0.05);
        border-radius: 8px;
        height: 24px;
        margin: 4px 0;
        overflow: hidden;
    }
    .genre-fill {
        height: 100%;
        border-radius: 8px;
        transition: width 0.5s ease;
    }
    
    /* Sidebar styling */
    .sidebar .sidebar-content {
        background: #0E1117;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem;
        color: #666;
        font-size: 0.85rem;
        border-top: 1px solid rgba(255,255,255,0.05);
        margin-top: 3rem;
    }
    
    /* Hide default Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ─── Sidebar ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎧 AudioFX Studio")
    st.markdown("---")
    
    page = st.radio(
        "Navigate to",
        ["🏠 Home", "🎤 Vocal Separation", "🎛️ AI Equalizer", "🔇 Noise Reduction", "📦 Batch Processing", "ℹ️ About"],
        index=0,
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.markdown(
        '<p style="color:#666;font-size:0.8rem;text-align:center;">'
        'Built with ❤️ using Python, PyTorch & Streamlit'
        '</p>',
        unsafe_allow_html=True
    )


# ═══════════════════════════════════════════════════════════════════
# 🏠 HOME PAGE
# ═══════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown(
        '<div class="main-header">'
        f'<h1>{APP_TITLE}</h1>'
        f'<p>{APP_DESCRIPTION}</p>'
        '</div>',
        unsafe_allow_html=True
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(
            '<div class="feature-card">'
            '<h3>🎤 Vocal Separation</h3>'
            '<p>Isolate vocals from instrumental tracks using deep learning. '
            'Powered by U-Net architecture and Meta\'s Demucs model.</p>'
            '</div>',
            unsafe_allow_html=True
        )
    
    with col2:
        st.markdown(
            '<div class="feature-card">'
            '<h3>🎛️ AI Equalizer</h3>'
            '<p>Automatically enhance audio with ML-driven genre detection '
            'and intelligent 10-band parametric EQ optimization.</p>'
            '</div>',
            unsafe_allow_html=True
        )
    
    st.markdown("### ⚡ How It Works")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**1️⃣ Upload**")
        st.markdown("Upload your audio file (WAV, MP3, FLAC)")
    with col2:
        st.markdown("**2️⃣ Process**")
        st.markdown("AI analyzes & processes your audio")
    with col3:
        st.markdown("**3️⃣ Download**")
        st.markdown("Listen & download the processed result")
    
    st.markdown("---")
    st.markdown("### 🧠 Tech Stack")
    
    tech_col1, tech_col2, tech_col3 = st.columns(3)
    with tech_col1:
        st.markdown("**DSP Core**")
        st.markdown("- STFT / iSTFT\n- Biquad IIR Filters\n- Mel Spectrograms\n- MFCC Extraction")
    with tech_col2:
        st.markdown("**ML Models**")
        st.markdown("- U-Net (Separation)\n- Demucs (Meta)\n- CNN (Genre Classifier)\n- PyTorch Backend")
    with tech_col3:
        st.markdown("**Features**")
        st.markdown("- 10-Band Parametric EQ\n- 14 EQ Presets\n- Real-time Visualization\n- Audio Comparison")


# ═══════════════════════════════════════════════════════════════════
# 🎤 VOCAL SEPARATION PAGE
# ═══════════════════════════════════════════════════════════════════
elif page == "🎤 Vocal Separation":
    st.markdown(
        '<div class="main-header">'
        '<h1>🎤 Vocal Separation</h1>'
        '<p>Isolate vocals from instrumentals using deep learning</p>'
        '</div>',
        unsafe_allow_html=True
    )
    
    # Method selection
    col1, col2 = st.columns([2, 1])
    with col1:
        method = st.selectbox(
            "Separation Method",
            ["demucs", "unet"],
            format_func=lambda x: "🔥 Demucs (Meta — High Quality)" if x == "demucs" else "🧪 U-Net (Custom Model)",
            help="Demucs provides production-quality results. U-Net is a custom educational model."
        )
    with col2:
        st.markdown(f'<span class="badge badge-info">Method: {method.upper()}</span>', unsafe_allow_html=True)
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload an audio file",
        type=["wav", "mp3", "flac", "ogg", "m4a"],
        help=f"Max file size: {MAX_FILE_SIZE_MB}MB"
    )
    
    if uploaded_file is not None:
        # Read file bytes once and reuse
        file_bytes = uploaded_file.read()
        uploaded_file.seek(0)
        
        # Save to persistent temp dir (not auto-deleted)
        tmp_dir = os.path.join(tempfile.gettempdir(), "audiofx_studio")
        os.makedirs(tmp_dir, exist_ok=True)
        tmp_path = os.path.join(tmp_dir, f"input_{uploaded_file.name}")
        with open(tmp_path, "wb") as f:
            f.write(file_bytes)
        
        # Show original audio
        st.markdown("### 🎵 Original Audio")
        audio_data, sr = load_audio(tmp_path)
        st.audio(file_bytes, format=f"audio/{uploaded_file.name.split('.')[-1]}")
        
        # Show waveform
        col1, col2 = st.columns(2)
        with col1:
            fig_wave = plot_waveform(audio_data, sr, title="Original Waveform")
            st.pyplot(fig_wave)
        with col2:
            fig_spec = plot_spectrogram(audio_data, sr, title="Original Spectrogram")
            st.pyplot(fig_spec)
        
        # Separate button
        st.markdown("---")
        if st.button("🚀 Separate Vocals", type="primary", use_container_width=True):
            with st.spinner(f"Separating audio using {method.upper()}... This may take 1-3 minutes."):
                try:
                    from separator.separate import run_separation
                    result = run_separation(tmp_path, method=method)
                    st.session_state["sep_result"] = result
                    st.session_state["sep_sr"] = sr
                    st.success(f"✅ Separation complete using **{result['method']}**!")
                except Exception as e:
                    st.error(f"❌ Separation failed: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
        
        # Display results from session state (persists across reruns)
        if "sep_result" in st.session_state:
            result = st.session_state["sep_result"]
            sep_sr = st.session_state["sep_sr"]
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 🎤 Vocals")
                vocals = result.get("vocals")
                if vocals is not None:
                    vocal_path = os.path.join(tmp_dir, "vocals_output.wav")
                    save_audio(vocals, vocal_path, sep_sr)
                    st.audio(vocal_path, format="audio/wav")
                    fig_v = plot_waveform(vocals, sep_sr, title="Vocals", color="#FF6B9D")
                    st.pyplot(fig_v)
                    with open(vocal_path, "rb") as f:
                        st.download_button("⬇️ Download Vocals", f, "vocals.wav", "audio/wav")
            
            with col2:
                st.markdown("### 🎸 Accompaniment")
                accompaniment = result.get("accompaniment")
                if accompaniment is not None:
                    acc_path = os.path.join(tmp_dir, "accompaniment_output.wav")
                    save_audio(accompaniment, acc_path, sep_sr)
                    st.audio(acc_path, format="audio/wav")
                    fig_a = plot_waveform(accompaniment, sep_sr, title="Accompaniment", color="#00FF88")
                    st.pyplot(fig_a)
                    with open(acc_path, "rb") as f:
                        st.download_button("⬇️ Download Accompaniment", f, "accompaniment.wav", "audio/wav")
            
            # Before/After comparison
            st.markdown("### 📊 Spectrogram Comparison")
            if vocals is not None and accompaniment is not None:
                fig_comp = plot_comparison(vocals, accompaniment, sep_sr,
                                           "Vocals Spectrogram", "Accompaniment Spectrogram")
                st.pyplot(fig_comp)


# ═══════════════════════════════════════════════════════════════════
# 🎛️ AI EQUALIZER PAGE
# ═══════════════════════════════════════════════════════════════════
elif page == "🎛️ AI Equalizer":
    st.markdown(
        '<div class="main-header">'
        '<h1>🎛️ AI Equalizer</h1>'
        '<p>Smart audio enhancement with ML-driven genre detection</p>'
        '</div>',
        unsafe_allow_html=True
    )
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload an audio file",
        type=["wav", "mp3", "flac", "ogg", "m4a"],
        help=f"Max file size: {MAX_FILE_SIZE_MB}MB",
        key="eq_uploader"
    )
    
    if uploaded_file is not None:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        
        try:
            audio_data, sr = load_audio(tmp_path)
            
            # Original audio player
            st.markdown("### 🎵 Original Audio")
            st.audio(uploaded_file, format=f"audio/{uploaded_file.name.split('.')[-1]}")
            
            # Mode selection
            st.markdown("---")
            eq_mode = st.radio(
                "EQ Mode",
                ["🤖 Auto (AI Genre Detection)", "🎯 Manual Genre Select", "🎚️ Custom EQ Sliders"],
                horizontal=True
            )
            
            gains = None
            genre_override = None
            
            if eq_mode == "🎯 Manual Genre Select":
                from equalizer.eq_presets import get_all_preset_names, get_preset
                preset_name = st.selectbox("Select Preset", get_all_preset_names(),
                                            format_func=lambda x: f"{get_preset(x)['name']} — {get_preset(x)['description']}")
                genre_override = preset_name
                preset = get_preset(preset_name)
                gains = preset["gains"]
                
                # Show EQ curve
                fig_eq = plot_eq_curve(gains, title=f"EQ Preset: {preset['name']}")
                st.pyplot(fig_eq)
            
            elif eq_mode == "🎚️ Custom EQ Sliders":
                st.markdown("#### Adjust EQ Bands")
                band_labels = [f"{f}Hz" if f < 1000 else f"{f // 1000}kHz" for f in EQ_BANDS]
                
                cols = st.columns(len(EQ_BANDS))
                gains = []
                for i, (col, label) in enumerate(zip(cols, band_labels)):
                    with col:
                        g = st.slider(label, -12.0, 12.0, 0.0, 0.5, key=f"eq_band_{i}")
                        gains.append(g)
                
                # Show EQ curve
                fig_eq = plot_eq_curve(gains, title="Custom EQ Curve")
                st.pyplot(fig_eq)
            
            else:
                # Auto mode — will detect genre when processing
                st.info("🤖 Genre will be auto-detected when you click Process")
            
            # Process button
            st.markdown("---")
            if st.button("⚡ Apply EQ", type="primary", use_container_width=True):
                with st.spinner("Processing audio..."):
                    try:
                        from equalizer.auto_eq import auto_equalize, analyze_audio
                        
                        # Run analysis first
                        analysis = analyze_audio(audio_data, sr)
                        
                        # Apply EQ
                        if gains is not None:
                            result = auto_equalize(audio_data, sr, custom_gains=gains)
                        elif genre_override is not None:
                            result = auto_equalize(audio_data, sr, genre_override=genre_override)
                        else:
                            result = auto_equalize(audio_data, sr)
                        
                        # ─── Results ──────────────────────────────────
                        st.success(f"✅ EQ Applied! Detected genre: **{result['genre'].title()}** "
                                   f"({result['confidence']*100:.1f}% confidence)")
                        
                        # Genre scores
                        if result.get("all_scores"):
                            st.markdown("#### 🎵 Genre Classification Results")
                            sorted_scores = sorted(result["all_scores"].items(), key=lambda x: x[1], reverse=True)
                            for genre, score in sorted_scores[:5]:
                                bar_width = int(score * 100)
                                colors = {
                                    "blues": "#3B82F6", "classical": "#8B5CF6", "country": "#F59E0B",
                                    "disco": "#EC4899", "hiphop": "#EF4444", "jazz": "#6366F1",
                                    "metal": "#1F2937", "pop": "#10B981", "reggae": "#22C55E", "rock": "#F97316"
                                }
                                color = colors.get(genre, "#00D4FF")
                                st.markdown(
                                    f'**{genre.title()}** ({score*100:.1f}%)'
                                    f'<div class="genre-bar"><div class="genre-fill" '
                                    f'style="width:{bar_width}%;background:{color};"></div></div>',
                                    unsafe_allow_html=True
                                )
                        
                        # Audio features
                        st.markdown("#### 📊 Audio Analysis")
                        feat_cols = st.columns(4)
                        features = analysis["features"]
                        with feat_cols[0]:
                            st.metric("🥁 Tempo", f"{features['tempo']:.0f} BPM")
                        with feat_cols[1]:
                            st.metric("☀️ Brightness", f"{features['brightness']*100:.1f}%")
                        with feat_cols[2]:
                            st.metric("🔊 Energy", f"{features['energy']*1000:.1f}")
                        with feat_cols[3]:
                            st.metric("📈 Noisiness", f"{features['noisiness']*100:.1f}%")
                        
                        # EQ Curve
                        st.markdown("#### 🎛️ Applied EQ Curve")
                        fig_eq = plot_eq_curve(result["gains"], title=f"EQ: {result['preset']['name']}")
                        st.pyplot(fig_eq)
                        
                        # Equalized audio
                        st.markdown("### 🎶 Equalized Audio")
                        eq_path = os.path.join(tempfile.gettempdir(), "audiofx_equalized.wav")
                        save_audio(result["audio"], eq_path, sr)
                        st.audio(eq_path, format="audio/wav")
                        
                        # Before/After comparison
                        st.markdown("### 📊 Before vs After")
                        fig_comp = plot_comparison(audio_data, result["audio"], sr,
                                                    "Original", "Equalized")
                        st.pyplot(fig_comp)
                        
                        # Download
                        with open(eq_path, "rb") as f:
                            st.download_button("⬇️ Download Equalized Audio", f,
                                             "equalized.wav", "audio/wav", use_container_width=True)
                    
                    except Exception as e:
                        st.error(f"❌ Processing failed: {str(e)}")
                        st.info("💡 If genre classification fails, try the Manual Genre Select mode.")
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)


# ═══════════════════════════════════════════════════════════════════
# 🔇 NOISE REDUCTION PAGE
# ═══════════════════════════════════════════════════════════════════
elif page == "🔇 Noise Reduction":
    st.markdown(
        '<div class="main-header">'
        '<h1>🔇 Noise Reduction</h1>'
        '<p>Remove background noise using AI-powered spectral gating</p>'
        '</div>',
        unsafe_allow_html=True
    )
    
    # Mode selection
    nr_mode = st.radio(
        "Denoising Mode",
        ["🤖 Adaptive (Auto)", "🎚️ Manual Control"],
        horizontal=True
    )
    
    # File upload
    nr_file = st.file_uploader(
        "Upload a noisy audio file",
        type=["wav", "mp3", "flac", "ogg", "m4a"],
        help=f"Max file size: {MAX_FILE_SIZE_MB}MB",
        key="nr_uploader"
    )
    
    if nr_file is not None:
        file_bytes = nr_file.read()
        nr_file.seek(0)
        
        tmp_dir = os.path.join(tempfile.gettempdir(), "audiofx_studio")
        os.makedirs(tmp_dir, exist_ok=True)
        tmp_path = os.path.join(tmp_dir, f"nr_input_{nr_file.name}")
        with open(tmp_path, "wb") as f:
            f.write(file_bytes)
        
        audio_data, sr = load_audio(tmp_path)
        
        st.markdown("### 🎵 Original Audio (Noisy)")
        st.audio(file_bytes, format=f"audio/{nr_file.name.split('.')[-1]}")
        
        col1, col2 = st.columns(2)
        with col1:
            fig_wave = plot_waveform(audio_data, sr, title="Original Waveform")
            st.pyplot(fig_wave)
        with col2:
            fig_spec = plot_spectrogram(audio_data, sr, title="Original Spectrogram")
            st.pyplot(fig_spec)
        
        # Manual controls
        strength = 1.0
        stationary = False
        if nr_mode == "🎚️ Manual Control":
            st.markdown("#### ⚙️ Settings")
            col1, col2 = st.columns(2)
            with col1:
                strength = st.slider("Noise Reduction Strength", 0.0, 1.0, 0.7, 0.05,
                                     help="Higher = more aggressive noise removal")
            with col2:
                stationary = st.checkbox("Stationary Noise",
                                         help="Check for constant noise (AC hum, fan). Uncheck for varying noise.")
        
        st.markdown("---")
        if st.button("🔇 Remove Noise", type="primary", use_container_width=True):
            with st.spinner("Removing noise... This takes a few seconds."):
                try:
                    from core.noise_reduction import reduce_noise, adaptive_denoise
                    
                    if nr_mode == "🤖 Adaptive (Auto)":
                        result = adaptive_denoise(audio_data, sr)
                        st.success(f"✅ Adaptive denoising complete! Mode: **{result['mode']}** | "
                                   f"SNR: {result['snr_db']:.1f} dB | Reduction: {result['reduction_db']:.1f} dB")
                    else:
                        result = reduce_noise(audio_data, sr, strength=strength, stationary=stationary)
                        st.success(f"✅ Noise reduction complete! Reduction: {result['reduction_db']:.1f} dB")
                    
                    st.session_state["nr_result"] = result
                    st.session_state["nr_sr"] = sr
                
                except Exception as e:
                    st.error(f"❌ Noise reduction failed: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
        
        # Display results
        if "nr_result" in st.session_state:
            result = st.session_state["nr_result"]
            nr_sr = st.session_state["nr_sr"]
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 🔊 Denoised Audio")
                denoised_path = os.path.join(tmp_dir, "denoised_output.wav")
                save_audio(result["audio"], denoised_path, nr_sr)
                st.audio(denoised_path, format="audio/wav")
                fig_d = plot_waveform(result["audio"], nr_sr, title="Denoised", color="#00FF88")
                st.pyplot(fig_d)
                with open(denoised_path, "rb") as f:
                    st.download_button("⬇️ Download Denoised", f, "denoised.wav", "audio/wav")
            
            with col2:
                st.markdown("### 🔉 Removed Noise")
                noise_path = os.path.join(tmp_dir, "noise_profile.wav")
                save_audio(result["noise_profile"], noise_path, nr_sr)
                st.audio(noise_path, format="audio/wav")
                fig_n = plot_waveform(result["noise_profile"], nr_sr, title="Noise Profile", color="#FF6B9D")
                st.pyplot(fig_n)
            
            # Before/After comparison
            st.markdown("### 📊 Before vs After")
            fig_comp = plot_comparison(audio_data, result["audio"], nr_sr,
                                       "Original (Noisy)", "Denoised")
            st.pyplot(fig_comp)


# ═══════════════════════════════════════════════════════════════════
# 📦 BATCH PROCESSING PAGE
# ═══════════════════════════════════════════════════════════════════
elif page == "📦 Batch Processing":
    st.markdown(
        '<div class="main-header">'
        '<h1>📦 Batch Processing</h1>'
        '<p>Process multiple audio files at once — separate, equalize, or denoise</p>'
        '</div>',
        unsafe_allow_html=True
    )
    
    # Task selection
    batch_task = st.selectbox(
        "Processing Task",
        ["Vocal Separation (Demucs)", "Noise Reduction", "AI Equalizer (Auto)"],
        help="Choose what to do with each uploaded file"
    )
    
    # File upload (multiple)
    batch_files = st.file_uploader(
        "Upload audio files",
        type=["wav", "mp3", "flac", "ogg", "m4a"],
        accept_multiple_files=True,
        help="Upload multiple files to process them all",
        key="batch_uploader"
    )
    
    if batch_files:
        st.markdown(f"**{len(batch_files)} file(s) uploaded**")
        
        # Show file list
        for i, f in enumerate(batch_files):
            size_kb = len(f.getvalue()) / 1024
            st.markdown(f"{i+1}. `{f.name}` ({size_kb:.0f} KB)")
        
        st.markdown("---")
        if st.button("⚡ Process All Files", type="primary", use_container_width=True):
            tmp_dir = os.path.join(tempfile.gettempdir(), "audiofx_studio", "batch")
            os.makedirs(tmp_dir, exist_ok=True)
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            results = []
            
            for i, uploaded in enumerate(batch_files):
                progress = (i) / len(batch_files)
                progress_bar.progress(progress)
                status_text.markdown(f"⏳ Processing **{uploaded.name}** ({i+1}/{len(batch_files)})...")
                
                # Save input file
                input_path = os.path.join(tmp_dir, f"input_{uploaded.name}")
                with open(input_path, "wb") as f:
                    f.write(uploaded.read())
                
                try:
                    audio_data, sr = load_audio(input_path)
                    
                    if batch_task == "Vocal Separation (Demucs)":
                        from separator.separate import run_separation
                        result = run_separation(input_path, method="demucs")
                        
                        base = os.path.splitext(uploaded.name)[0]
                        vocal_path = os.path.join(tmp_dir, f"{base}_vocals.wav")
                        acc_path = os.path.join(tmp_dir, f"{base}_accompaniment.wav")
                        save_audio(result["vocals"], vocal_path, sr)
                        save_audio(result["accompaniment"], acc_path, sr)
                        results.append({"name": uploaded.name, "status": "✅", "files": [vocal_path, acc_path]})
                    
                    elif batch_task == "Noise Reduction":
                        from core.noise_reduction import adaptive_denoise
                        result = adaptive_denoise(audio_data, sr)
                        
                        base = os.path.splitext(uploaded.name)[0]
                        out_path = os.path.join(tmp_dir, f"{base}_denoised.wav")
                        save_audio(result["audio"], out_path, sr)
                        results.append({"name": uploaded.name, "status": "✅", "files": [out_path],
                                        "info": f"SNR: {result['snr_db']:.1f}dB, Mode: {result['mode']}"})
                    
                    elif batch_task == "AI Equalizer (Auto)":
                        from equalizer.auto_eq import auto_equalize
                        result = auto_equalize(audio_data, sr)
                        
                        base = os.path.splitext(uploaded.name)[0]
                        out_path = os.path.join(tmp_dir, f"{base}_equalized.wav")
                        save_audio(result["audio"], out_path, sr)
                        results.append({"name": uploaded.name, "status": "✅", "files": [out_path],
                                        "info": f"Genre: {result['genre']} ({result['confidence']*100:.0f}%)"})
                
                except Exception as e:
                    results.append({"name": uploaded.name, "status": "❌", "error": str(e), "files": []})
            
            progress_bar.progress(1.0)
            status_text.markdown("✅ **All files processed!**")
            st.session_state["batch_results"] = results
        
        # Display results
        if "batch_results" in st.session_state:
            results = st.session_state["batch_results"]
            
            st.markdown("### 📋 Results")
            for r in results:
                with st.expander(f"{r['status']} {r['name']}", expanded=r['status'] == '✅'):
                    if r['status'] == '❌':
                        st.error(f"Error: {r.get('error', 'Unknown')}")
                    else:
                        if r.get('info'):
                            st.info(r['info'])
                        for fpath in r.get('files', []):
                            fname = os.path.basename(fpath)
                            st.audio(fpath, format="audio/wav")
                            with open(fpath, "rb") as f:
                                st.download_button(f"⬇️ {fname}", f, fname, "audio/wav",
                                                   key=f"dl_{fname}")
            
            # Download all as individual files
            st.markdown("---")
            st.markdown("💡 *Download each file individually using the buttons above.*")


# ═══════════════════════════════════════════════════════════════════
# ℹ️ ABOUT PAGE
# ═══════════════════════════════════════════════════════════════════
elif page == "ℹ️ About":
    st.markdown(
        '<div class="main-header">'
        '<h1>ℹ️ About AudioFX Studio</h1>'
        '<p>An ML + DSP Project for Audio Processing</p>'
        '</div>',
        unsafe_allow_html=True
    )
    
    st.markdown("""
    ### 🎯 Project Overview
    
    **AudioFX Studio** is a Python-based audio processing tool that combines 
    **Machine Learning** with **Digital Signal Processing** to provide:
    
    1. **Vocal Separation** — Isolate vocals from instrumentals using deep learning
    2. **AI Equalizer** — Automatically optimize audio EQ based on genre detection
    
    ---
    
    ### 🏗️ Architecture
    
    ```
    ┌─────────────────────────────────────────────────────────┐
    │                    Streamlit Web UI                      │
    ├──────────────────────┬──────────────────────────────────┤
    │   Vocal Separation   │          AI Equalizer            │
    │                      │                                  │
    │  ┌──────────────┐    │   ┌────────────────────────┐    │
    │  │   U-Net       │    │   │  Feature Extraction     │    │
    │  │   (Custom)    │    │   │  (MFCC, Spectral, etc.) │    │
    │  └──────┬───────┘    │   └──────────┬─────────────┘    │
    │         │            │              │                    │
    │  ┌──────┴───────┐    │   ┌──────────┴─────────────┐    │
    │  │   Demucs      │    │   │  Genre Classifier (CNN) │    │
    │  │   (Meta)      │    │   └──────────┬─────────────┘    │
    │  └──────┬───────┘    │              │                    │
    │         │            │   ┌──────────┴─────────────┐    │
    │         ▼            │   │  EQ Presets + DSP        │    │
    │  Separated Stems     │   │  Biquad IIR Filters      │    │
    │  (Vocals + Instr.)   │   └─────────────────────────┘    │
    └──────────────────────┴──────────────────────────────────┘
    ```
    
    ---
    
    ### 📦 Tech Stack
    
    | Component | Technology |
    |-----------|-----------|
    | **Language** | Python 3.8+ |
    | **ML Framework** | PyTorch |
    | **Audio Processing** | librosa, scipy, soundfile |
    | **Separation** | Custom U-Net + Meta Demucs |
    | **Web UI** | Streamlit |
    | **Visualization** | matplotlib |
    
    ---
    
    ### 📚 DSP Concepts Used
    
    - **STFT / iSTFT** — Time-frequency analysis & reconstruction
    - **Mel Spectrograms** — Perceptual frequency representation  
    - **MFCC** — Timbral feature extraction
    - **Biquad IIR Filters** — Parametric EQ (peaking, shelf filters)
    - **Spectral Analysis** — Centroid, bandwidth, rolloff, contrast
    
    ### 🤖 ML Concepts Used
    
    - **U-Net** — Encoder-decoder with skip connections for masking
    - **CNN** — Convolutional classifier for genre detection
    - **Soft Masking** — Sigmoid-based source separation
    - **Transfer Learning** — Pre-trained Demucs model
    
    ---
    
    ### 🚀 Getting Started
    
    ```bash
    # Install dependencies
    pip install -r requirements.txt
    
    # Run the app
    streamlit run app.py
    
    # (Optional) Train genre classifier on GTZAN
    python -c "from equalizer.genre_classifier import train_genre_classifier; train_genre_classifier('path/to/gtzan')"
    ```
    """)
    
    st.markdown(
        '<div class="footer">'
        '🎧 AudioFX Studio — ML + DSP Audio Processing | '
        'Built with Python, PyTorch & Streamlit'
        '</div>',
        unsafe_allow_html=True
    )

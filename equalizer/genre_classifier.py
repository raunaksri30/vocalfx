"""
AudioFX Studio — Genre Classifier (CNN)
Lightweight CNN trained on Mel spectrograms to classify music into 10 genres.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GENRE_LABELS, GENRE_MODEL_PATH, N_MELS


class GenreClassifierCNN(nn.Module):
    """
    Lightweight CNN for music genre classification.
    
    Input:  Mel spectrogram (batch, 1, n_mels, time_frames)
    Output: Genre probabilities (batch, 10)
    
    Architecture:
        3 Conv blocks (Conv2d → BN → ReLU → MaxPool → Dropout)
        → Global Average Pooling → FC layers → Softmax
    """
    
    def __init__(self, n_classes=10, n_mels=N_MELS):
        super().__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.3)
        )
        
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))  # Global Average Pooling
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, n_classes)
        )
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.classifier(x)
        return x


def create_genre_classifier(device="cpu"):
    """Create a genre classifier model."""
    model = GenreClassifierCNN(n_classes=len(GENRE_LABELS))
    return model.to(device)


def load_genre_model(model_path: str = None, device: str = "cpu") -> GenreClassifierCNN:
    """
    Load a pre-trained genre classifier.
    
    Returns model in eval mode.
    """
    if model_path is None:
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            GENRE_MODEL_PATH
        )
    
    model = create_genre_classifier(device)
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"[INFO] Loaded genre classifier from {model_path}")
    else:
        print(f"[INFO] No pre-trained genre model found at {model_path}")
        print("       Using default weights. Run training first for accurate results.")
    
    model.eval()
    return model


def predict_genre(audio: np.ndarray, sr: int = 22050, model: GenreClassifierCNN = None,
                  device: str = "cpu") -> dict:
    """
    Predict music genre from audio.
    
    Args:
        audio: Audio signal as numpy array
        sr: Sample rate
        model: Pre-loaded model (loads default if None)
        device: Device for inference
    
    Returns:
        {
            "genre": str,           # Predicted genre label
            "confidence": float,    # Confidence score (0-1)
            "all_scores": dict      # All genre probabilities
        }
    """
    from equalizer.feature_extractor import extract_mel_spectrogram_for_cnn
    
    if model is None:
        model = load_genre_model(device=device)
    
    # Extract Mel spectrogram
    mel_spec = extract_mel_spectrogram_for_cnn(audio, sr)
    
    # Convert to tensor: (n_mels, T) → (1, 1, n_mels, T)
    mel_tensor = torch.FloatTensor(mel_spec).unsqueeze(0).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        logits = model(mel_tensor)
        probabilities = F.softmax(logits, dim=1).squeeze().cpu().numpy()
    
    # Get top prediction
    predicted_idx = np.argmax(probabilities)
    predicted_genre = GENRE_LABELS[predicted_idx]
    confidence = float(probabilities[predicted_idx])
    
    # All scores
    all_scores = {genre: float(prob) for genre, prob in zip(GENRE_LABELS, probabilities)}
    
    return {
        "genre": predicted_genre,
        "confidence": confidence,
        "all_scores": all_scores
    }


# ─── Training Utilities ──────────────────────────────────────────
# These functions allow training the genre classifier on the GTZAN dataset.
# The user needs to download GTZAN separately.

def train_genre_classifier(data_dir: str, epochs: int = 50, batch_size: int = 32,
                            lr: float = 0.001, save_path: str = None):
    """
    Train the genre classifier on GTZAN-style dataset.
    
    Expected directory structure:
        data_dir/
            blues/
                blues.00000.wav
                ...
            classical/
                ...
            ...
    """
    from torch.utils.data import Dataset, DataLoader, random_split
    from equalizer.feature_extractor import extract_mel_spectrogram_for_cnn
    import librosa
    
    class GenreDataset(Dataset):
        def __init__(self, data_dir):
            self.samples = []
            for label_idx, genre in enumerate(GENRE_LABELS):
                genre_dir = os.path.join(data_dir, genre)
                if os.path.exists(genre_dir):
                    for fname in os.listdir(genre_dir):
                        if fname.endswith((".wav", ".mp3", ".au")):
                            self.samples.append((
                                os.path.join(genre_dir, fname),
                                label_idx
                            ))
            print(f"[INFO] Found {len(self.samples)} audio files across {len(GENRE_LABELS)} genres")
        
        def __len__(self):
            return len(self.samples)
        
        def __getitem__(self, idx):
            path, label = self.samples[idx]
            try:
                audio, sr = librosa.load(path, sr=22050, duration=30)
                mel_spec = extract_mel_spectrogram_for_cnn(audio, sr)
                return torch.FloatTensor(mel_spec).unsqueeze(0), label
            except Exception as e:
                print(f"[WARNING] Failed to load {path}: {e}")
                # Return a zero spectrogram as fallback
                return torch.zeros(1, N_MELS, 130), 0
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Training on device: {device}")
    
    # Dataset & DataLoader
    dataset = GenreDataset(data_dir)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Model, loss, optimizer
    model = create_genre_classifier(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    best_val_acc = 0.0
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()
        
        train_acc = 100.0 * correct / total
        
        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total += batch_y.size(0)
                correct += predicted.eq(batch_y).sum().item()
        
        val_acc = 100.0 * correct / total if total > 0 else 0
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch + 1}/{epochs} | "
              f"Train Loss: {train_loss / len(train_loader):.4f} | "
              f"Train Acc: {train_acc:.2f}% | "
              f"Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            if save_path is None:
                save_path = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    GENRE_MODEL_PATH
                )
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"  → Saved best model (val_acc: {val_acc:.2f}%)")
    
    print(f"\n[DONE] Best validation accuracy: {best_val_acc:.2f}%")
    return model

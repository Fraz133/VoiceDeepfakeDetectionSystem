import os
import time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchaudio.transforms as T
import soundfile as sf
import librosa
import numpy as np
import pandas as pd
from pathlib import Path
import timm
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ==========================================
# 1. Configuration (Hyperparameters)
# ==========================================
class CFG:
    # Set this to the path where your Kaggle AUDIO folder is
    DATA_ROOT = Path("ML_Dataset/KAGGLE/AUDIO") 
    
    SR = 16000           # Sample rate for voice (16kHz is standard for speech)
    SEGMENT_SECS = 3     # 3-second audio crops
    N_FFT = 1024
    HOP_LENGTH = 320
    N_MELS = 64
    FMIN = 20
    FMAX = 8000          # Voice frequencies rarely exceed 8kHz
    
    BACKBONE = 'mobilenetv3_large_100' # High accuracy backbone
    BATCH_SIZE = 64      # Kaggle T4 GPUs can handle larger batches
    EPOCHS = 10          # 10 epochs for full learning
    LR = 1e-3
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    # Notice: We removed MAX_SAMPLES because Kaggle GPU can process all 11,000 files very fast

print(f"Using device: {CFG.DEVICE}")

# ==========================================
# 2. Dataset Preparation
# ==========================================
def get_file_list():
    data = []
    real_dir = CFG.DATA_ROOT / "REAL"
    fake_dir = CFG.DATA_ROOT / "FAKE"
    
    # Label 0 for REAL, Label 1 for FAKE (SPOOFED)
    if real_dir.exists():
        for f in os.listdir(real_dir):
            if f.endswith('.wav'): data.append({"filepath": str(real_dir / f), "label": 0.0})
            
    if fake_dir.exists():
        for f in os.listdir(fake_dir):
            if f.endswith('.wav'): data.append({"filepath": str(fake_dir / f), "label": 1.0})
            
    return pd.DataFrame(data)

# ==========================================
# 3. Audio Loading & Log-Mel Spectrogram
# ==========================================
class LogMelTransform(nn.Module):
    def __init__(self):
        super().__init__()
        self.mel = T.MelSpectrogram(
            sample_rate=CFG.SR, n_fft=CFG.N_FFT,
            hop_length=CFG.HOP_LENGTH, n_mels=CFG.N_MELS,
            f_min=CFG.FMIN, f_max=CFG.FMAX, power=2.0)
        self.to_db = T.AmplitudeToDB(stype='power', top_db=80.0)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        mel = self.mel(waveform)
        logmel = self.to_db(mel)
        # Strict Min-Max Normalization per spectrogram
        mn = logmel.min(dim=-1, keepdim=True)[0].min(dim=-2, keepdim=True)[0]
        mx = logmel.max(dim=-1, keepdim=True)[0].max(dim=-2, keepdim=True)[0]
        logmel = (logmel - mn) / (mx - mn + 1e-6)
        return logmel.unsqueeze(1) # Add channel dimension -> (B, 1, Mels, Time)

class VoiceDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
        self.target_len = CFG.SR * CFG.SEGMENT_SECS

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            # Load audio quickly
            w, sr = sf.read(row['filepath'], dtype='float32')
            if w.ndim > 1: w = w.mean(axis=1) # stereo to mono
            if sr != CFG.SR:
                w = librosa.resample(w, orig_sr=sr, target_sr=CFG.SR)
        except:
            w = np.zeros(self.target_len, dtype=np.float32)
            
        w = torch.from_numpy(w).float()
        
        # Pad or Crop to exact length
        if len(w) < self.target_len:
            w = torch.nn.functional.pad(w, (0, self.target_len - len(w)))
        elif len(w) > self.target_len:
            # random crop during training for robustness
            start = np.random.randint(0, len(w) - self.target_len)
            w = w[start:start + self.target_len]
            
        return w, torch.tensor([row['label']], dtype=torch.float32)

# ==========================================
# 4. Neural Network Architecture
# ==========================================
class AttentionPool(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.attn = nn.Sequential(nn.Linear(in_dim, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, x):
        w = torch.softmax(self.attn(x), dim=1)
        return (x * w).sum(dim=1)

class VoiceDeepfakeCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            CFG.BACKBONE, pretrained=True, in_chans=1, num_classes=0, global_pool='')
        feat_dim = self.backbone.num_features
        self.pool = AttentionPool(feat_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(0.3),
            nn.Linear(feat_dim, 1) # Binary classification: 1 output node
        )

    def forward(self, x):
        feat = self.backbone(x)      # (B, C, H, W)
        feat = feat.mean(dim=2)      # Average over frequency -> (B, C, W)
        feat = feat.permute(0, 2, 1) # -> (B, W, C)
        feat = self.pool(feat)       # Attention pooling over time -> (B, C)
        return self.head(feat)

# ==========================================
# 5. Training Loop
# ==========================================
def train_model():
    df = get_file_list()
    if len(df) == 0:
        print("Error: No audio files found. Check your DATA_ROOT path.")
        return

    print(f"Found {len(df)} audio files. Splitting train/val...")
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    
    train_loader = DataLoader(VoiceDataset(train_df), batch_size=CFG.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(VoiceDataset(val_df), batch_size=CFG.BATCH_SIZE, shuffle=False)
    
    logmel_transform = LogMelTransform().to(CFG.DEVICE)
    model = VoiceDeepfakeCNN().to(CFG.DEVICE)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.LR)
    
    best_loss = float('inf')
    
    print("\nStarting Training...")
    for epoch in range(CFG.EPOCHS):
        # TRAIN
        model.train()
        train_loss = 0
        for waves, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{CFG.EPOCHS} [Train]"):
            waves, labels = waves.to(CFG.DEVICE), labels.to(CFG.DEVICE)
            optimizer.zero_grad()
            
            specs = logmel_transform(waves)
            logits = model(specs)
            loss = criterion(logits, labels)
            
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        # VALIDATE
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for waves, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{CFG.EPOCHS} [Valid]"):
                waves, labels = waves.to(CFG.DEVICE), labels.to(CFG.DEVICE)
                specs = logmel_transform(waves)
                logits = model(specs)
                loss = criterion(logits, labels)
                val_loss += loss.item()
                
                preds = torch.sigmoid(logits) > 0.5
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                
        val_loss /= len(val_loader)
        accuracy = correct / total
        print(f"Epoch {epoch+1} Results -> Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {val_loss:.4f} | Val Accuracy: {accuracy*100:.2f}%")
        
        # Save best model
        if val_loss < best_loss:
            best_loss = val_loss
            os.makedirs('models', exist_ok=True)
            torch.save(model.state_dict(), 'models/voice_deepfake_pytorch.pt')
            print("  [*] Model saved!")

if __name__ == "__main__":
    train_model()

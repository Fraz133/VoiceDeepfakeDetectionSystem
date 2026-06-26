import os
import glob
import torch
import torchaudio
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import timm
from sklearn.model_selection import train_test_split
import numpy as np

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATA_DIR = "/kaggle/input/the-fake-or-real-dataset"
BATCH_SIZE = 128       # Maximize batch size for T4 GPUs
EPOCHS = 8             # Increased to 8 epochs for better learning
LEARNING_RATE = 3e-4
SAMPLE_RATE = 16000
MAX_DURATION = 3.0     # 3 seconds is plenty for deepfake detection
MAX_SAMPLES = int(SAMPLE_RATE * MAX_DURATION)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_FILES_PER_CLASS = 15000 # Use up to 30,000 files total (Massive increase for accuracy!)

print(f"Using device: {DEVICE}")

# ==========================================
# 2. DATASET CLASS (Mel Spectrograms)
# ==========================================
class DeepfakeAudioDataset(Dataset):
    def __init__(self, file_paths, labels, is_train=True):
        self.file_paths = file_paths
        self.labels = labels
        
        self.melspec_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_mels=128,    # Restored to 128 for much higher resolution audio features
            n_fft=1024,
            hop_length=512
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        label = self.labels[idx]
        
        try:
            wav, sr = torchaudio.load(file_path)
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)
            if sr != SAMPLE_RATE:
                resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=SAMPLE_RATE)
                wav = resampler(wav)
                
            # SKIP THE FIRST 3 SECONDS (silence/breathing)
            skip_samples = int(3.0 * SAMPLE_RATE)
            if wav.shape[1] > skip_samples:
                wav = wav[:, skip_samples:]
                
        except Exception:
            wav = torch.zeros((1, MAX_SAMPLES))

        if wav.shape[1] < MAX_SAMPLES:
            pad_amount = MAX_SAMPLES - wav.shape[1]
            wav = torch.nn.functional.pad(wav, (0, pad_amount))
        elif wav.shape[1] > MAX_SAMPLES:
            wav = wav[:, :MAX_SAMPLES]

        mel = self.melspec_transform(wav)
        mel_db = self.amplitude_to_db(mel)
        mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)
        mel_db = mel_db.expand(3, -1, -1)
        
        return mel_db, torch.tensor(label, dtype=torch.long)

# ==========================================
# 3. PREPARE DATA
# ==========================================
import os
import random

all_files = []
# Recursively search all of /kaggle/input because Kaggle often adds unpredictable subfolders
for root, _, files in os.walk("/kaggle/input"):
    for file in files:
        if file.lower().endswith((".wav", ".mp3", ".flac")):
            all_files.append(os.path.join(root, file))

fake_files = [f for f in all_files if '/fake/' in f.lower().replace('\\', '/')]
real_files = [f for f in all_files if '/real/' in f.lower().replace('\\', '/')]

# SHUFFLE AND LIMIT THE DATA FOR EXTREME SPEED
random.seed(42)
random.shuffle(real_files)
random.shuffle(fake_files)
real_files = real_files[:MAX_FILES_PER_CLASS]
fake_files = fake_files[:MAX_FILES_PER_CLASS]

print(f"Found {len(real_files)} REAL files and {len(fake_files)} FAKE files.")

all_paths = real_files + fake_files
# Labels: 0 for REAL, 1 for FAKE
all_labels = [0]*len(real_files) + [1]*len(fake_files)

train_paths, val_paths, train_labels, val_labels = train_test_split(
    all_paths, all_labels, test_size=0.2, random_state=42, stratify=all_labels
)

train_loader = DataLoader(DeepfakeAudioDataset(train_paths, train_labels), batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader = DataLoader(DeepfakeAudioDataset(val_paths, val_labels, is_train=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

# ==========================================
# 4. FRIEND'S APPROACH: PyTorch CNN Model
# ==========================================
# Using a pretrained MobileNetV3 (fast, robust, exact same as your friend's notebook)
model = timm.create_model('mobilenetv3_large_100', pretrained=True, num_classes=2)
model = model.to(DEVICE)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()

# ==========================================
# 5. TRAINING LOOP
# ==========================================
best_acc = 0.0

for epoch in range(EPOCHS):
    model.train()
    total_loss, correct, total = 0, 0, 0
    
    for i, (mels, labels) in enumerate(train_loader):
        mels, labels = mels.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(mels)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
        if i % 50 == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}] Step [{i}/{len(train_loader)}] Loss: {loss.item():.4f}")
            
    train_acc = correct / total
    
    # Validation
    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for mels, labels in val_loader:
            mels, labels = mels.to(DEVICE), labels.to(DEVICE)
            outputs = model(mels)
            preds = outputs.argmax(dim=1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)
            
    val_acc = val_correct / val_total
    print(f"--- Epoch {epoch+1} Summary ---")
    print(f"Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}%")
    
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), "/kaggle/working/best_deepfake_cnn.pth")
        print(">>> Saved new best model!")

print("Training complete! Download 'best_deepfake_cnn.pth' from the output folder.")

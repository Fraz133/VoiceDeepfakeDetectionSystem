import subprocess, sys

def pip_install(pkg):
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])

for p in ['timm==0.9.16', 'audiomentations==0.34.1', 'colorednoise==2.2.0']:
    pip_install(p)

print('Dependencies installed.')

# ========================================

import os, gc, math, time, random, warnings, json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import GradScaler, autocast

import torchaudio
import torchaudio.transforms as T

import timm
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

import librosa
import soundfile as sf

import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['figure.dpi'] = 120

warnings.filterwarnings('ignore')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_GPUS = torch.cuda.device_count()
print(f'Device   : {DEVICE}')
print(f'Num GPUs : {NUM_GPUS}')
for i in range(NUM_GPUS):
    props = torch.cuda.get_device_properties(i)
    print(f'  GPU {i} : {props.name}  |  {props.total_memory/1e9:.1f} GB  |  sm_{props.major}{props.minor}')
torch.backends.cudnn.benchmark = True
print('Imports OK.')

print(f"PyTorch {torch.__version__} | CUDA {torch.version.cuda} | GPUs: {torch.cuda.device_count()}")
for _g in range(torch.cuda.device_count()):
    print(f"  GPU {_g}: {torch.cuda.get_device_name(_g)} ({torch.cuda.get_device_properties(_g).total_memory//1024**2} MB VRAM)")


# ========================================

class CFG:
    # Paths
    DATA_ROOT       = Path('/kaggle/input/competitions/birdclef-2024')
    TRAIN_AUDIO     = DATA_ROOT / 'train_audio'
    TEST_AUDIO      = DATA_ROOT / 'test_soundscapes'
    UNLABELED_AUDIO = DATA_ROOT / 'unlabeled_soundscapes'
    TRAIN_META      = DATA_ROOT / 'train_metadata.csv'
    SAMPLE_SUB      = DATA_ROOT / 'sample_submission.csv'
    TAXONOMY        = DATA_ROOT / 'eBird_Taxonomy_v2021.csv'
    OUTPUT_DIR      = Path('/kaggle/working')

    # Audio
    SR              = 32000
    SEGMENT_SECS    = 5
    HOP_SECS        = 5
    N_FFT           = 1024
    HOP_LENGTH      = 320
    N_MELS          = 64
    FMIN            = 20
    FMAX            = 16000
    POWER           = 2.0
    TOP_DB          = 80.0

    # Model
    BACKBONE        = 'mobilenetv3_large_100'  # fast + mobile-friendly
    PRETRAINED      = True
    DROP_RATE       = 0.3
    DROP_PATH_RATE  = 0.2

    # Training — T4 x2 settings
    EPOCHS          = 8
    BATCH_SIZE      = 64       # 128 fits T4 16GB comfortably
    GRAD_ACCUM      = 1
    LR              = 1e-3
    WEIGHT_DECAY    = 1e-4
    WARMUP_EPOCHS   = 3
    MIN_LR          = 1e-6
    CLIP_GRAD       = 5.0
    LABEL_SMOOTHING = 0.05
    MIXUP_ALPHA     = 0.5
    FOCAL_GAMMA     = 2.0
    AMP             = True
    NUM_WORKERS     = 2         # soundfile is fast enough for 4 workers

    # CV
    N_FOLDS         = 3
    SEED            = 42

    # Early stopping
    PATIENCE        = 5

    # Checkpointing / resume
    RESUME_TRAINING = True

    # SpecAugment
    FREQ_MASK_PARAM = 24
    TIME_MASK_PARAM = 40
    N_FREQ_MASKS    = 2
    N_TIME_MASKS    = 2

    # Thresholding
    DEFAULT_THRESH  = 0.5
    OOF_THRESH_GRID = np.arange(0.1, 0.91, 0.05)

    # Rare-class handling
    RARE_MAX_SAMPLES = 500
    RARE_THRESH      = 50

CFG.OUTPUT_DIR.mkdir(exist_ok=True)

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

seed_everything(CFG.SEED)

# Path sanity check
print('Config ready. Checking paths...')
all_ok = True
for name, p in [('DATA_ROOT', CFG.DATA_ROOT), ('TRAIN_META', CFG.TRAIN_META),
                ('SAMPLE_SUB', CFG.SAMPLE_SUB), ('TRAIN_AUDIO', CFG.TRAIN_AUDIO)]:
    exists = Path(p).exists()
    print(f'  [{"OK" if exists else "MISSING"}] {name}: {p}')
    if not exists: all_ok = False
if not all_ok:
    print('\nWARNING: Some paths missing. Check your Kaggle dataset attachment.')
else:
    print('All paths OK.')

# ========================================

train_df   = pd.read_csv(CFG.TRAIN_META)
sample_sub = pd.read_csv(CFG.SAMPLE_SUB)

TARGET_COLS = [c for c in sample_sub.columns if c != 'row_id']
NUM_CLASSES = len(TARGET_COLS)
print(f'Target species : {NUM_CLASSES}')
print(f'Train rows     : {len(train_df)}')
print(f'Columns        : {list(train_df.columns)}')

print(f"\nDataset loaded:")
print(f"  Total rows     : {len(train_df)}")
print(f"  Unique species : {train_df['primary_label'].nunique()}")
print(f"  Columns        : {list(train_df.columns)}")


# ========================================

class_counts = train_df['primary_label'].value_counts()
print(f'Min / Median / Max samples: {class_counts.min()} / {class_counts.median()} / {class_counts.max()}')

rare_classes = class_counts[class_counts < CFG.RARE_THRESH].index.tolist()
print(f'Rare classes (<{CFG.RARE_THRESH} samples): {len(rare_classes)}')

fig, axes = plt.subplots(1, 2, figsize=(16, 4))
class_counts.hist(bins=50, ax=axes[0])
axes[0].set_title('Sample count distribution')
axes[0].set_xlabel('Samples'); axes[0].set_ylabel('Classes')
class_counts.sort_values().tail(30).plot(kind='barh', ax=axes[1])
axes[1].set_title('Top-30 most frequent classes')
plt.tight_layout(); plt.show()

# ========================================

# ── EDA Chart: Species Distribution ────────────────────────────────────────
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['figure.dpi'] = 110

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# 1. Top-30 species by recording count
class_counts = train_df['primary_label'].value_counts()
top30 = class_counts.head(30)
axes[0].barh(top30.index[::-1], top30.values[::-1], color='steelblue')
axes[0].set_title('Top 30 Most Common Species', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Number of recordings')

# 2. Distribution of recording counts (all species)
axes[1].hist(class_counts.values, bins=40, color='salmon', edgecolor='white')
axes[1].axvline(class_counts.median(), color='black', linestyle='--', label=f'Median = {class_counts.median():.0f}')
axes[1].set_title('Recording Count Distribution (all 182 species)', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Recordings per species')
axes[1].set_ylabel('Number of species')
axes[1].legend()

plt.tight_layout()
plt.savefig('/kaggle/working/eda_species_distribution.png', bbox_inches='tight')
plt.show()

rare = (class_counts < 50).sum()
common = (class_counts >= 200).sum()
print(f"Rare species (< 50 recordings) : {rare}")
print(f"Common species (>= 200 recordings): {common}")
print(f"This imbalance is WHY we use FocalBCELoss + oversampling!")


# ========================================

# Audio integrity check — soundfile handles OGG correctly on Kaggle
integrity_errors = []
sample_rows = train_df.sample(min(100, len(train_df)), random_state=CFG.SEED)

for _, row in sample_rows.iterrows():
    fpath = CFG.TRAIN_AUDIO / row['filename']
    if not fpath.exists():
        integrity_errors.append(('missing', str(fpath)))
        continue
    try:
        info = sf.info(str(fpath))
        if info.frames == 0:
            integrity_errors.append(('zero_frames', str(fpath)))
    except Exception:
        integrity_errors.append(('decode_error', str(fpath)))

print(f'Checked 100 files — errors: {len(integrity_errors)}')
for e in integrity_errors[:5]: print(' ', e)

BAD_PATHS = set(p for _, p in integrity_errors)

print(f"\nAudio integrity check complete.")
print(f"  Valid files   : {len(train_df)}")


# ========================================

# Label policy: primary=1.0, secondary=0.5 (soft multi-label)
label2idx = {lbl: i for i, lbl in enumerate(TARGET_COLS)}
idx2label = {v: k for k, v in label2idx.items()}

def build_label_vector(row: pd.Series) -> np.ndarray:
    vec = np.zeros(NUM_CLASSES, dtype=np.float32)
    primary = row.get('primary_label', '')
    if isinstance(primary, str) and primary in label2idx:
        vec[label2idx[primary]] = 1.0
    secondary_raw = row.get('secondary_labels', '[]')
    if isinstance(secondary_raw, str):
        try:
            secondaries = json.loads(secondary_raw.replace("'", '"'))
        except Exception:
            secondaries = []
        for s in secondaries:
            if isinstance(s, str) and s in label2idx:
                vec[label2idx[s]] = max(vec[label2idx[s]], 0.5)
    return vec

train_df['filepath'] = train_df['filename'].apply(
    lambda fn: str(CFG.TRAIN_AUDIO / fn))
train_df = train_df[
    (~train_df['filepath'].isin(BAD_PATHS)) &
    (train_df['primary_label'].isin(label2idx))
].reset_index(drop=True)

train_df['label_vec'] = [build_label_vector(r) for _, r in train_df.iterrows()]
print(f'Clean training samples after filtering: {len(train_df)}')

# ========================================

import os
import numpy as np
import soundfile as sf
import librosa
import torch
import random
from pathlib import Path
from tqdm.auto import tqdm

# 1. Setup the Cache
CACHE_DIR = Path('/kaggle/working/audio_cache')
CACHE_DIR.mkdir(exist_ok=True)

# 2. Pre-extract 5-second clips for every file
def preextract_clips(df, target_sr=CFG.SR, seg_secs=CFG.SEGMENT_SECS):
    needed_frames = int(seg_secs * target_sr)
    failed = 0
    
    # We only do this for the train_df
    for _, row in tqdm(df.iterrows(), total=len(df), desc='Building Fast Cache'):
        cache_path = CACHE_DIR / (Path(row['filepath']).stem + '.npy')
        if cache_path.exists(): continue
        
        try:
            info = sf.info(row['filepath'])
            file_sr = info.samplerate
            total_frames = info.frames
            needed_native = int(seg_secs * file_sr)
            
            # Pick a random 5s chunk once
            start = random.randint(0, max(0, total_frames - needed_native))
            data, _ = sf.read(row['filepath'], start=start, frames=needed_native, dtype='float32')
            
            if data.ndim == 2: data = data.mean(axis=1)
            if file_sr != target_sr:
                data = librosa.resample(data, orig_sr=file_sr, target_sr=target_sr)
            
            # Ensure exact length
            if len(data) < needed_frames:
                data = np.pad(data, (0, needed_frames - len(data)))
            else:
                data = data[:needed_frames]
                
            np.save(cache_path, data.astype(np.float32))
        except Exception:
            failed += 1
            np.save(cache_path, np.zeros(needed_frames, dtype=np.float32))

preextract_clips(train_df)

# 3. Update the paths in train_df
train_df['cache_path'] = train_df['filepath'].apply(
    lambda p: str(CACHE_DIR / (Path(p).stem + '.npy'))
)
print('Cache complete. Every training file is now a fast .npy file!')


# ========================================

# Stratified Group K-Fold: stratify by species, group by author to prevent data leakage
sgkf = StratifiedGroupKFold(n_splits=CFG.N_FOLDS, shuffle=True,
                             random_state=CFG.SEED)

group_col = 'author' if 'author' in train_df.columns else 'filename'
print(f'Grouping by: {group_col}')

train_df['fold'] = -1
for fold, (tr_idx, val_idx) in enumerate(
        sgkf.split(train_df, train_df['primary_label'],
                   train_df[group_col])):
    train_df.loc[val_idx, 'fold'] = fold

for f in range(CFG.N_FOLDS):
    val_size = (train_df['fold'] == f).sum()
    n_cls    = train_df[train_df['fold'] == f]['primary_label'].nunique()
    print(f'  Fold {f}: val_size={val_size:5d} | species_covered={n_cls}')

print(f"\nCross-validation setup:")
for _f in range(CFG.N_FOLDS):
    _tr = (train_df['fold'] != _f).sum()
    _vl = (train_df['fold'] == _f).sum()
    print(f"  Fold {_f}: train={_tr}, val={_vl}")


# ========================================

import soundfile as sf
import librosa
import numpy as np
import torch

def load_audio(path: str, target_sr: int = CFG.SR) -> torch.Tensor:
    """Ultra-fast audio loading using soundfile, returning a PyTorch Tensor."""
    try:
        data, sr = sf.read(str(path), dtype='float32', always_2d=False)
        
        # Convert stereo to mono
        if data.ndim == 2:
            data = data.mean(axis=1)
            
        # Resample if needed using librosa (already installed on Kaggle)
        if sr != target_sr:
            data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
            
        return torch.from_numpy(data).float()
    except Exception as e:
        # Return silent tensor on corruption
        return torch.zeros(target_sr * CFG.SEGMENT_SECS, dtype=torch.float32)

print("Fast audio loader ready (Returns torch.Tensor).")


# ========================================

# Log-Mel spectrogram — runs on GPU (T4 sm_75 is fully compatible)

class LogMelTransform(nn.Module):
    """(B, samples) -> (B, 1, n_mels, time_frames) normalised to [0,1]."""

    def __init__(self):
        super().__init__()
        self.mel = T.MelSpectrogram(
            sample_rate=CFG.SR, n_fft=CFG.N_FFT,
            hop_length=CFG.HOP_LENGTH, n_mels=CFG.N_MELS,
            f_min=CFG.FMIN, f_max=CFG.FMAX,
            power=CFG.POWER, normalized=True)
        self.to_db = T.AmplitudeToDB(stype='power', top_db=CFG.TOP_DB)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        mel = self.mel(waveform)
        logmel = self.to_db(mel)
        mn = logmel.min(dim=-1, keepdim=True)[0].min(dim=-2, keepdim=True)[0]
        mx = logmel.max(dim=-1, keepdim=True)[0].max(dim=-2, keepdim=True)[0]
        logmel = (logmel - mn) / (mx - mn + 1e-6)
        return logmel.unsqueeze(1)          # (B, 1, n_mels, T)

LOGMEL = LogMelTransform().to(DEVICE)

# Sanity check
with torch.no_grad():
    _d = torch.randn(4, CFG.SR * CFG.SEGMENT_SECS).to(DEVICE)
    _o = LOGMEL(_d)
    print(f'Mel output shape: {_o.shape}')  # (4, 1, 128, ~500)
del _d, _o

print("\nLog-Mel transform ready.")
print(f"  Input  : waveform (B, {CFG.SR*CFG.SEGMENT_SECS}) at {CFG.SR} Hz")
print(f"  Output : spectrogram (B, 1, {CFG.N_MELS}, {int(CFG.SR*CFG.SEGMENT_SECS/CFG.HOP_LENGTH)+1})")
print(f"  Device : {DEVICE}")


# ========================================

try:
    import colorednoise as cn
    HAS_CN = True
except ImportError:
    HAS_CN = False


def add_colored_noise(w: torch.Tensor, prob: float = 0.5) -> torch.Tensor:
    if random.random() > prob or not HAS_CN:
        return w
    beta  = random.uniform(0, 2)
    noise = torch.from_numpy(
        cn.powerlaw_psd_gaussian(beta, w.shape[0]).astype(np.float32))
    snr   = 10 ** (random.uniform(10, 30) / 20)
    sig_rms   = w.pow(2).mean().sqrt().clamp(1e-8)
    noise_rms = noise.pow(2).mean().sqrt().clamp(1e-8)
    return (w + (sig_rms / (noise_rms * snr)) * noise).clamp(-1, 1)


def gain_jitter(w: torch.Tensor, prob: float = 0.5) -> torch.Tensor:
    if random.random() > prob:
        return w
    return (w * (10 ** (random.uniform(-6, 6) / 20))).clamp(-1, 1)


def time_shift(w: torch.Tensor, prob: float = 0.5) -> torch.Tensor:
    if random.random() > prob:
        return w
    return torch.roll(w, random.randint(-CFG.SR // 2, CFG.SR // 2))


class SpecAugment(nn.Module):
    def __init__(self):
        super().__init__()
        self.fm = T.FrequencyMasking(CFG.FREQ_MASK_PARAM)
        self.tm = T.TimeMasking(CFG.TIME_MASK_PARAM)

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        s = spec.squeeze(1)
        for _ in range(CFG.N_FREQ_MASKS): s = self.fm(s)
        for _ in range(CFG.N_TIME_MASKS): s = self.tm(s)
        return s.unsqueeze(1)

SPEC_AUG = SpecAugment().to(DEVICE)


def mixup_batch(x: torch.Tensor, y: torch.Tensor,
                alpha: float = CFG.MIXUP_ALPHA):
    if alpha == 0:
        return x, y
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    return lam*x + (1-lam)*x[idx], lam*y + (1-lam)*y[idx]

print('Augmentation modules ready.')

# ========================================

SEG_LEN = CFG.SR * CFG.SEGMENT_SECS

def pad_or_crop(w: torch.Tensor, length: int, is_train: bool) -> torch.Tensor:
    if len(w) < length:
        w = torch.nn.functional.pad(w, (0, length - len(w)))
    elif len(w) > length:
        # Centre crop since they are already pre-extracted
        start = (len(w) - length) // 2
        w = w[start:start + length]
    return w

class BirdDataset(Dataset):
    def __init__(self, df: pd.DataFrame, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        
        # INSTANT LOADING from cache
        try:
            w = torch.from_numpy(np.load(row['cache_path'])).float()
        except:
            w = torch.zeros(SEG_LEN)

        if self.is_train:
            w = add_colored_noise(w)
            w = gain_jitter(w)
            w = time_shift(w)
            
        w = pad_or_crop(w, SEG_LEN, self.is_train)

        if not torch.isfinite(w).all():
            w = torch.zeros(SEG_LEN)

        return w, torch.tensor(row['label_vec'], dtype=torch.float32)

print('Dataset now uses Fast .npy Cache.')


# ========================================

class AttentionPool(nn.Module):
    """Learnable temporal attention pooling over CNN feature sequence."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(in_dim, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        w = torch.softmax(self.attn(x), dim=1)  # (B, T, 1)
        return (x * w).sum(dim=1)               # (B, C)


class BirdModel(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.backbone = timm.create_model(
            CFG.BACKBONE, pretrained=CFG.PRETRAINED,
            in_chans=1, num_classes=0, global_pool='',
            drop_rate=CFG.DROP_RATE,
            drop_path_rate=CFG.DROP_PATH_RATE)
        feat_dim = self.backbone.num_features
        self.pool = AttentionPool(feat_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(CFG.DROP_RATE),
            nn.Linear(feat_dim, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, F, T)
        feat = self.backbone(x)             # (B, C, H, W)
        feat = feat.mean(dim=2)             # (B, C, W) — avg over freq
        feat = feat.permute(0, 2, 1)        # (B, W, C)
        feat = self.pool(feat)              # (B, C)
        return self.head(feat)              # (B, num_classes)

# Verify on GPU 0
with torch.no_grad():
    _m = BirdModel().to(DEVICE)
    _x = torch.randn(2, 1, CFG.N_MELS, 500).to(DEVICE)
    _y = _m(_x)
    print(f'Output shape : {_y.shape}')  # (2, 182)
    print(f'Parameters   : {sum(p.numel() for p in _m.parameters())/1e6:.1f} M')
    print(f'GPUs available: {torch.cuda.device_count()}')
del _m, _x, _y



# ========================================

from tqdm.auto import tqdm

def train_epoch(model, loader, optimizer, scheduler,
                criterion, scaler, device) -> float:
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    pbar = tqdm(enumerate(loader), total=len(loader), desc='  Train', leave=False)

    for step, (waves, labels) in pbar:
        waves  = waves.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast('cuda', enabled=CFG.AMP):
            specs          = LOGMEL(waves)
            specs          = SPEC_AUG(specs)
            specs, labels  = mixup_batch(specs, labels)
            logits         = model(specs)
            loss           = criterion(logits, labels) / CFG.GRAD_ACCUM

        if not torch.isfinite(loss):
            optimizer.zero_grad()
            continue

        scaler.scale(loss).backward()

        if (step + 1) % CFG.GRAD_ACCUM == 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), CFG.CLIP_GRAD)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()

        total_loss += loss.item() * CFG.GRAD_ACCUM
        pbar.set_postfix({'loss': f"{loss.item() * CFG.GRAD_ACCUM:.4f}"})

    return total_loss / max(1, len(loader))


@torch.no_grad()
def val_epoch(model, loader, device):
    model.eval()
    all_logits, all_labels = [], []

    pbar = tqdm(loader, total=len(loader), desc='  Valid', leave=False)

    for waves, labels in pbar:
        waves = waves.to(device, non_blocking=True)
        with autocast('cuda', enabled=CFG.AMP):
            specs = local_logmel(waves)
            logits = model(specs)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(labels.numpy())

    all_logits = np.concatenate(all_logits, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    probs      = 1 / (1 + np.exp(-all_logits))

    aucs = []
    for c in range(NUM_CLASSES):
        if all_labels[:, c].sum() == 0:
            continue
        try:
            aucs.append(roc_auc_score(all_labels[:, c], probs[:, c]))
        except Exception:
            pass

    macro_auc = float(np.mean(aucs)) if aucs else 0.0
    return macro_auc, probs, all_labels

print('Phase 7 ready: train_epoch & val_epoch with tqdm progress bars.')



# ========================================

# ==========================================
# Phase 6 — Loss Function & Class Weights
# ==========================================

def compute_pos_weight(df: pd.DataFrame, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Calculate positive weights for BCE to handle severe class imbalance."""
    labels = np.stack(df['label_vec'].values)
    pos_counts = labels.sum(axis=0)
    neg_counts = len(df) - pos_counts
    # clamp to avoid inf/zero division on missing classes
    pos_counts = np.clip(pos_counts, 1, None)
    weights = neg_counts / pos_counts
    # dampen extreme weights
    weights = np.log1p(weights)
    return torch.tensor(weights, dtype=torch.float32)

class FocalBCELoss(nn.Module):
    """BCEWithLogitsLoss with Focal weighting for hard-example mining."""
    def __init__(self, pos_weight: torch.Tensor, gamma: float = CFG.FOCAL_GAMMA):
        super().__init__()
        self.gamma = gamma
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='none')

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probas = torch.sigmoid(logits)
        p_t = probas * targets + (1 - probas) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma
        return (focal_weight * bce_loss).mean()



# ========================================

def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_epochs: int,
    total_epochs: int,
    steps_per_epoch: int,
    num_cycles: float = 0.5
):
    """Cosine learning rate scheduler with linear warmup."""
    from torch.optim.lr_scheduler import LambdaLR
    import math
    
    num_warmup_steps = warmup_epochs * steps_per_epoch
    num_training_steps = total_epochs * steps_per_epoch
    
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))
        
    return LambdaLR(optimizer, lr_lambda)

print("Scheduler function 'get_cosine_schedule_with_warmup' is ready.")


# ========================================

import threading
import sys
from tqdm import tqdm  # Switch to standard tqdm for better threading support

oof_probs   = np.zeros((len(train_df), NUM_CLASSES), dtype=np.float32)
oof_labels  = np.zeros((len(train_df), NUM_CLASSES), dtype=np.float32)
fold_scores = [0.0] * CFG.N_FOLDS
fold_times  = [0.0] * CFG.N_FOLDS
lock        = threading.Lock()

NUM_GPUS = torch.cuda.device_count()
print(f"Available GPUs: {NUM_GPUS}")

logmel_per_gpu = {}
for g in range(NUM_GPUS):
    dev = torch.device(f'cuda:{g}')
    logmel_per_gpu[g] = LogMelTransform().to(dev)
    logmel_per_gpu[g].eval()
print(f"Created LOGMEL on {NUM_GPUS} GPU(s). Starting training...\n")

def train_fold(fold, gpu_id):
    device       = torch.device(f'cuda:{gpu_id}')
    local_logmel = logmel_per_gpu[gpu_id]

    fold_start   = time.time()
    best_path    = CFG.OUTPUT_DIR / f'model_fold{fold}.pt'
    ckpt_path    = CFG.OUTPUT_DIR / f'checkpoint_fold{fold}.pt'
    start_epoch  = 0
    best_auc     = 0.0
    patience_ctr = 0

    tr_df = train_df[train_df['fold'] != fold].copy()
    vl_df = train_df[train_df['fold'] == fold].copy()

    tr_loader = DataLoader(
        BirdDataset(tr_df, is_train=True),
        batch_size=CFG.BATCH_SIZE, shuffle=True,
        num_workers=CFG.NUM_WORKERS, pin_memory=True,
        drop_last=True, persistent_workers=True, prefetch_factor=2)

    vl_loader = DataLoader(
        BirdDataset(vl_df, is_train=False),
        batch_size=CFG.BATCH_SIZE * 2, shuffle=False,
        num_workers=CFG.NUM_WORKERS, pin_memory=True,
        persistent_workers=True, prefetch_factor=2)

    model     = BirdModel().to(device)
    criterion = FocalBCELoss(pos_weight=compute_pos_weight(tr_df).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.LR,
                                   weight_decay=CFG.WEIGHT_DECAY, eps=1e-6)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, CFG.WARMUP_EPOCHS, CFG.EPOCHS, len(tr_loader))
    scaler    = GradScaler('cuda', enabled=CFG.AMP)

    if CFG.RESUME_TRAINING and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        scaler.load_state_dict(ckpt['scaler'])
        start_epoch  = ckpt['epoch'] + 1
        best_auc     = ckpt['best_auc']
        patience_ctr = ckpt.get('patience_ctr', 0)
            # NEW SKIP LOGIC: If the model is fully baked, skip the oven!
    elif CFG.RESUME_TRAINING and best_path.exists():
        with lock: print(f'\n[Fold {fold}] Already fully trained! Skipping straight to validation.')
        start_epoch = CFG.EPOCHS  # This forces the code to skip the training 'for' loop


    for epoch in range(start_epoch, CFG.EPOCHS):
        t0 = time.time()

        # ── TRAIN ──
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()
        
        # position=gpu_id + file=sys.stdout ensures they show up even in threads
        pbar = tqdm(enumerate(tr_loader), total=len(tr_loader),
                    desc=f'G{gpu_id}|F{fold} Ep{epoch+1:02d}',
                    position=gpu_id, file=sys.stdout, leave=True)
                    
        for step, (waves, labels) in pbar:
            waves  = waves.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with autocast('cuda', enabled=CFG.AMP):
                specs          = local_logmel(waves)
                specs          = SPEC_AUG(specs)
                specs, labels  = mixup_batch(specs, labels)
                logits         = model(specs)
                loss           = criterion(logits, labels) / CFG.GRAD_ACCUM
                
            if not torch.isfinite(loss):
                optimizer.zero_grad()
                continue
                
            scaler.scale(loss).backward()
            if (step + 1) % CFG.GRAD_ACCUM == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), CFG.CLIP_GRAD)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                
            total_loss += loss.item() * CFG.GRAD_ACCUM
            
            # Update bar every 5 steps to reduce output noise
            if step % 5 == 0:
                pbar.set_postfix({'loss': f"{loss.item()*CFG.GRAD_ACCUM:.4f}"})
        
        tr_loss = total_loss / max(1, len(tr_loader))

        # ── VALIDATE ──
        model.eval()
        all_logits_v, all_labels_v = [], []
        
        with torch.no_grad():
            for waves, labels in vl_loader:
                waves = waves.to(device, non_blocking=True)
                with autocast('cuda', enabled=CFG.AMP):
                    specs  = local_logmel(waves)
                    logits = model(specs)
                all_logits_v.append(logits.float().cpu().numpy())
                all_labels_v.append(labels.numpy())

        all_logits_v = np.concatenate(all_logits_v, axis=0)
        all_labels_v = np.concatenate(all_labels_v, axis=0)
        probs_v      = 1 / (1 + np.exp(-all_logits_v))
        
        aucs = []
        for cc in range(NUM_CLASSES):
            if all_labels_v[:, cc].sum() == 0: continue
            try: aucs.append(roc_auc_score(all_labels_v[:, cc], probs_v[:, cc]))
            except Exception: pass
        vl_auc = float(np.mean(aucs)) if aucs else 0.0

        with lock:
            print(f'\n[Fold {fold}] Ep {epoch+1:02d} | Loss: {tr_loss:.4f} | AUC: {vl_auc:.4f} | {time.time()-t0:.0f}s')

        if vl_auc > best_auc:
            best_auc     = vl_auc
            patience_ctr = 0
            torch.save(model.state_dict(), best_path)
        else:
            patience_ctr += 1

        torch.save({
            'epoch': epoch, 'fold': fold, 'model': model.state_dict(),
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict(), 'best_auc': best_auc,
            'patience_ctr': patience_ctr,
        }, ckpt_path)

        if epoch >= CFG.WARMUP_EPOCHS and patience_ctr >= CFG.PATIENCE:
            with lock: print(f'\n[Fold {fold}] Early stop at epoch {epoch+1}.')
            break

    # ── BEST OOF PREDICTIONS ──
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()
    all_logits_f, all_labels_f = [], []
    with torch.no_grad():
        for waves, labels in vl_loader:
            waves = waves.to(device, non_blocking=True)
            with autocast('cuda', enabled=CFG.AMP):
                all_logits_f.append(model(local_logmel(waves)).float().cpu().numpy())
                all_labels_f.append(labels.numpy())
                
        vl_probs = 1 / (1 + np.exp(-np.concatenate(all_logits_f, axis=0)))
    val_labels = np.concatenate(all_labels_f, axis=0)
    val_idx = train_df[train_df['fold'] == fold].index
    
    # Force recalculate the AUC so it isn't 0.0 if we skipped training
    aucs_f = []
    for cc in range(NUM_CLASSES):
        if val_labels[:, cc].sum() == 0: continue
        try: aucs_f.append(roc_auc_score(val_labels[:, cc], vl_probs[:, cc]))
        except Exception: pass
    actual_auc = float(np.mean(aucs_f)) if aucs_f else 0.0
    
    with lock:
        oof_probs[val_idx]  = vl_probs
        oof_labels[val_idx] = val_labels
        fold_scores[fold]   = actual_auc
        fold_times[fold]    = time.time() - fold_start
        print(f'\n[Fold {fold}] COMPLETED | Final OOF AUC: {actual_auc:.4f} | Time: {fold_times[fold]/60:.1f}m')

    if ckpt_path.exists(): ckpt_path.unlink()
    del model, optimizer, scheduler, scaler, criterion, tr_loader, vl_loader
    gc.collect()
    torch.cuda.empty_cache()


# ── RUN ──
folds = list(range(CFG.N_FOLDS))
pair_idx = 0
while pair_idx < len(folds):
    batch   = folds[pair_idx : pair_idx + NUM_GPUS]
    threads = []
    print(f"\n--- Starting Folds {batch} ---")
    for i, fold in enumerate(batch):
        gpu_id = i % NUM_GPUS
        t = threading.Thread(target=train_fold, args=(fold, gpu_id))
        t.start()
        threads.append(t)
    for t in threads: t.join()
    pair_idx += NUM_GPUS

print(f'\n{"="*60}\nCross-validation complete!')
print(f'Fold AUCs: {[f"{s:.4f}" for s in fold_scores]}')


# ========================================

# ── Training Results Chart ──────────────────────────────────────────────────
# (Run this after all folds finish)
import matplotlib.pyplot as plt
import numpy as np

if fold_scores and any(s > 0 for s in fold_scores):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Fold AUC bar chart
    folds = [f"Fold {i}" for i in range(len(fold_scores))]
    colors = ['#2ecc71' if s == max(fold_scores) else '#3498db' for s in fold_scores]
    axes[0].bar(folds, fold_scores, color=colors, edgecolor='white', linewidth=0.5)
    axes[0].axhline(np.mean(fold_scores), color='red', linestyle='--',
                    label=f'Mean AUC = {np.mean(fold_scores):.4f}')
    axes[0].set_ylim(0.5, 1.0)
    axes[0].set_title('Per-Fold ROC-AUC', fontsize=13, fontweight='bold')
    axes[0].set_ylabel('ROC-AUC')
    axes[0].legend()

    # Training time bar chart
    times_min = [t/60 for t in fold_times]
    axes[1].bar(folds, times_min, color='#9b59b6', edgecolor='white', linewidth=0.5)
    axes[1].set_title('Training Time per Fold', fontsize=13, fontweight='bold')
    axes[1].set_ylabel('Minutes')
    for j, v in enumerate(times_min):
        axes[1].text(j, v + 0.5, f'{v:.1f}m', ha='center', fontsize=9)

    plt.suptitle(f'BirdCLEF 2024 Cross-Validation Results | Mean AUC = {np.mean(fold_scores):.4f}',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('/kaggle/working/cv_results.png', bbox_inches='tight')
    plt.show()
    print(f"Mean AUC: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")
    print(f"Total training time: {sum(fold_times)/60:.1f} minutes")
else:
    print("Training not yet complete — run the training loop first.")


# ========================================

per_class_auc = {}
for c in range(NUM_CLASSES):
    if oof_labels[:, c].sum() == 0:
        continue
    try:
        per_class_auc[TARGET_COLS[c]] = roc_auc_score(
            oof_labels[:, c], oof_probs[:, c])
    except Exception:
        pass

auc_s = pd.Series(per_class_auc).sort_values()
print('Bottom-10 (hardest):')
print(auc_s.head(10).to_string())
print('\nTop-10 (easiest):')
print(auc_s.tail(10).to_string())
print(f'\nOverall macro AUC (OOF): {auc_s.mean():.4f}')

auc_s.hist(bins=30, figsize=(8, 3))
plt.title('Per-class OOF AUC distribution')
plt.xlabel('AUC')
plt.tight_layout(); plt.show()

# ========================================

def best_f1_threshold(y_true, y_prob, grid):
    best_t, best_f1 = CFG.DEFAULT_THRESH, 0.0
    for t in grid:
        pred = (y_prob >= t).astype(int)
        tp   = (pred * y_true).sum()
        denom = 2*tp + (pred*(1-y_true)).sum() + ((1-pred)*y_true).sum()
        f1 = 2*tp / denom if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return float(best_t)

CLASS_THRESHOLDS = np.full(NUM_CLASSES, CFG.DEFAULT_THRESH)
for c in range(NUM_CLASSES):
    if oof_labels[:, c].sum() >= 5:
        CLASS_THRESHOLDS[c] = best_f1_threshold(
            oof_labels[:, c], oof_probs[:, c], CFG.OOF_THRESH_GRID)

np.save(CFG.OUTPUT_DIR / 'class_thresholds.npy', CLASS_THRESHOLDS)

pd.Series(CLASS_THRESHOLDS).hist(bins=20, figsize=(8, 3))
plt.title('Calibrated per-class thresholds')
plt.tight_layout(); plt.show()
print(f'Thresholds saved. Mean = {CLASS_THRESHOLDS.mean():.3f}')

# ========================================

def load_fold_models() -> List[nn.Module]:
    models = []
    for fold in range(CFG.N_FOLDS):
        p = CFG.OUTPUT_DIR / f'model_fold{fold}.pt'
        if not p.exists():
            print(f'[WARN] Fold {fold} checkpoint not found.')
            continue
        # Load as plain BirdModel (weights saved unwrapped)
        m = BirdModel().to(DEVICE)
        m.load_state_dict(torch.load(p, map_location=DEVICE, weights_only=True))
        m.eval()
        models.append(m)
    print(f'Loaded {len(models)} fold models for ensemble.')
    return models


@torch.no_grad()
def predict_soundscape(models, waveform, smooth=True) -> np.ndarray:
    """
    Predict (n_segments, 182) float32 probability array for a full soundscape.
    """
    segs = segment_audio(waveform, SEG_LEN, SEG_LEN)
    all_probs = []
    INFER_BS = 32  # larger batch for T4

    for i in range(0, len(segs), INFER_BS):
        batch = segs[i: i + INFER_BS]
        w = torch.stack(batch).to(DEVICE, non_blocking=True)

        with autocast('cuda', enabled=CFG.AMP):
            s      = LOGMEL(w)
            logits = torch.zeros(len(batch), NUM_CLASSES, device=DEVICE)
            for m in models:
                logits += m(s)
            logits /= len(models)

        all_probs.extend(torch.sigmoid(logits).float().cpu().numpy())

    arr = np.array(all_probs, dtype=np.float32)

    if smooth and len(arr) >= 3:
        smoothed = np.zeros_like(arr)
        for i in range(len(arr)):
            lo, hi = max(0, i-1), min(len(arr), i+2)
            smoothed[i] = arr[lo:hi].mean(axis=0)
        arr = smoothed

    return arr

print('Inference utilities ready.')

# ========================================

fold_models       = load_fold_models()
CLASS_THRESHOLDS  = np.load(CFG.OUTPUT_DIR / 'class_thresholds.npy')
# fold_times is set by the training loop; default to [] for inference-only runs
if 'fold_times' not in dir():
    fold_times = []

test_files = sorted(CFG.TEST_AUDIO.glob('*.ogg'))
if not test_files:
    test_files = sorted(CFG.TEST_AUDIO.glob('*.flac'))
print(f'Test soundscapes found: {len(test_files)}')

submission_rows = []

for tf in test_files:
    sid      = tf.stem
    waveform = load_audio(str(tf))

    # Edge: unreadable test file -> fill zeros
    if waveform is None:
        print(f'[WARN] Cannot load {tf.name} — filling zeros.')
        for seg_idx in range(600 // CFG.SEGMENT_SECS):
            row = {'row_id': f'{sid}_{(seg_idx+1)*CFG.SEGMENT_SECS}'}
            row.update(dict(zip(TARGET_COLS,
                                np.zeros(NUM_CLASSES).tolist())))
            submission_rows.append(row)
        continue

    seg_probs = predict_soundscape(fold_models, waveform)

    for seg_idx, probs in enumerate(seg_probs):
        row_id = f'{sid}_{(seg_idx+1)*CFG.SEGMENT_SECS}'
        row = {'row_id': row_id}
        row.update(dict(zip(TARGET_COLS, probs.tolist())))
        submission_rows.append(row)

    del waveform, seg_probs
    gc.collect()

submission_df = pd.DataFrame(submission_rows)

# Align columns
for mc in set(sample_sub.columns) - set(submission_df.columns):
    submission_df[mc] = 0.0
submission_df = submission_df[sample_sub.columns]

# Edge: NaN / Inf / out-of-range guard on final output
submission_df[TARGET_COLS] = (
    submission_df[TARGET_COLS].fillna(0.0).clip(0.0, 1.0))

sub_path = CFG.OUTPUT_DIR / 'submission.csv'
submission_df.to_csv(sub_path, index=False)
print(f'submission.csv saved -> {sub_path}')
print(f'Shape : {submission_df.shape}')
print(submission_df.head(3))

# ========================================

ENABLE_PSEUDO      = False
PSEUDO_CONF_THRESH = 0.8   # only trust high-confidence predictions
PSEUDO_MAX_FILES   = 200   # cap unlabeled files processed

if ENABLE_PSEUDO:
    unlabeled_files = sorted(CFG.UNLABELED_AUDIO.glob('*.ogg'))[:PSEUDO_MAX_FILES]
    print(f'Processing {len(unlabeled_files)} unlabeled soundscapes...')

    pseudo_records = []
    for ufile in unlabeled_files:
        w = load_audio(str(ufile))
        if w is None:
            continue
        sp = predict_soundscape(fold_models, w, smooth=True)
        for seg_idx, probs in enumerate(sp):
            max_p  = probs.max()
            top_c  = probs.argmax()
            if max_p < PSEUDO_CONF_THRESH:
                continue
            if TARGET_COLS[top_c] not in label2idx:
                continue
            lv = np.zeros(NUM_CLASSES, dtype=np.float32)
            lv[top_c] = max_p
            pseudo_records.append({
                'filepath': str(ufile),
                'primary_label': TARGET_COLS[top_c],
                'label_vec': lv, 'fold': -1})
        del w, sp

    pseudo_df = pd.DataFrame(pseudo_records)
    print(f'Pseudo segments : {len(pseudo_df)}')
    print(f'Species covered : {pseudo_df["primary_label"].nunique()}')
    print('To use: concat pseudo_df with tr_df inside each fold (fold!=-1 rows only).')
else:
    print('Pseudo-label boost disabled. Set ENABLE_PSEUDO=True to activate.')

# ========================================

exp_log = {
    'backbone': CFG.BACKBONE, 'n_folds': CFG.N_FOLDS,
    'epochs': CFG.EPOCHS, 'batch_size': CFG.BATCH_SIZE,
    'lr': CFG.LR, 'mixup_alpha': CFG.MIXUP_ALPHA,
    'focal_gamma': CFG.FOCAL_GAMMA, 'label_smoothing': CFG.LABEL_SMOOTHING,
    'n_mels': CFG.N_MELS, 'fold_aucs': fold_scores,
    'mean_auc': float(np.mean(fold_scores)),
    'std_auc': float(np.std(fold_scores)),
    'n_classes': NUM_CLASSES, 'rare_class_count': len(rare_classes),
    'pseudo_used': ENABLE_PSEUDO,
    'fold_times_min': [round(t/60, 2) for t in fold_times],
    'total_train_time_min': round(sum(fold_times)/60, 2) if fold_times else 0,
}
with open(CFG.OUTPUT_DIR / 'experiment_log.json', 'w') as f:
    json.dump(exp_log, f, indent=2)

print('Experiment Summary')
print(f'  Backbone     : {CFG.BACKBONE}')
print(f'  Mean OOF AUC : {np.mean(fold_scores):.4f} +/- {np.std(fold_scores):.4f}')
print(f'  Fold scores  : {fold_scores}')
print(f'  Fold times   : {[f"{t/60:.1f}min" for t in fold_times]}')
print(f'  Total train  : {sum(fold_times)/60:.1f} min')
print(f'  Submission   : {sub_path}')

# ========================================

import random
import IPython.display as ipd
import numpy as np
import torch

# --- The missing 5-second division function ---
def segment_audio(waveform: torch.Tensor, seg_len: int, hop_len: int) -> list:
    segs = []
    if len(waveform) < seg_len:
        segs.append(torch.nn.functional.pad(waveform, (0, seg_len - len(waveform))))
    else:
        for i in range(0, len(waveform) - seg_len + 1, hop_len):
            segs.append(waveform[i:i + seg_len])
    return segs

print("Loading ensemble (this will find all 3 trained models)...")
ensemble = load_fold_models()

def test_random_samples(num_samples=5):
    # Pick random files from the dataset
    test_rows = train_df.sample(num_samples, random_state=random.randint(0, 10000))
    
    for i, (_, row) in enumerate(test_rows.iterrows()):
        print("\n" + "=" * 60)
        print(f"🎧 TEST CASE #{i+1}")
        print("=" * 60)
        
        true_primary = row['primary_label']
        true_secondary = row.get('secondary_labels', '[]')
        file_path = row['filepath']
        
        print(f"✅ TRUE Primary Bird:   {true_primary}")
        print(f"✅ TRUE Secondary:      {true_secondary}")
        
        # Load the full audio file
        try:
            full_audio, sr = sf.read(file_path, dtype='float32')
            if full_audio.ndim == 2:
                full_audio = full_audio.mean(axis=1)
            if sr != CFG.SR:
                full_audio = librosa.resample(full_audio, orig_sr=sr, target_sr=CFG.SR)
            waveform = torch.from_numpy(full_audio).float()
        except Exception as e:
            print(f"Error loading audio: {e}")
            continue

        print(f"⏱️ Audio Length: {len(waveform)/CFG.SR:.1f} seconds")
        
        segs = segment_audio(waveform, SEG_LEN, SEG_LEN)
        all_probs = []
        INFER_BS = 128
        
        # ADDED: torch.no_grad() tells PyTorch we are not training, just testing!
        with torch.no_grad():
            for step_idx in range(0, len(segs), INFER_BS):
                batch = segs[step_idx: step_idx + INFER_BS]
                w = torch.stack(batch).to(DEVICE, non_blocking=True)
                
                with autocast('cuda', enabled=CFG.AMP):
                    s = LOGMEL(w)
                    logits = torch.zeros(len(batch), NUM_CLASSES, device=DEVICE)
                    for m in ensemble:
                        logits += m(s)
                    logits /= len(ensemble) # Average the 3 models
                
                # Detach and move to CPU
                all_probs.extend(torch.sigmoid(logits).float().detach().cpu().numpy())
            
        probs = np.array(all_probs, dtype=np.float32)
        
        # Find the highest confidence for each bird across the whole recording
        max_probs = probs.max(axis=0)
        
        # Get the Top 3 Guesses
        top3_indices = np.argsort(max_probs)[-3:][::-1]
        
        print("\n🤖 3-MODEL ENSEMBLE TOP PREDICTIONS:")
        for rank, idx in enumerate(top3_indices):
            pred_bird = idx2label[idx]
            pred_conf = max_probs[idx] * 100
            
            # Check if the model got it right!
            if pred_bird == true_primary:
                marker = "⭐ CORRECT PRIMARY"
            elif pred_bird in true_secondary:
                marker = "✔️ CORRECT SECONDARY"
            else:
                marker = "❌ WRONG"
                
            print(f"  {rank+1}. {pred_bird:15s} | {pred_conf:5.1f}% Confidence | {marker}")
        
        # Show an audio player so you can listen to the bird
        display(ipd.Audio(file_path))

# Run the test!
test_random_samples(5)


# ========================================


import joblib
import librosa
import numpy as np
import os

model_stack = joblib.load('models/complex_stacking_model.pkl')
scaler = joblib.load('models/final_scaler.pkl')

def extract_for_stacking(file_path):
    y, sr = librosa.load(file_path, sr=None, duration=2.0)
    chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr))
    rms = np.mean(librosa.feature.rms(y=y))
    cent = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    bw = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    roll = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y=y))
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_means = [np.mean(m) for m in mfccs]
    return np.array([chroma, rms, cent, bw, roll, zcr] + mfcc_means).reshape(1, -1)

for folder in ['REAL', 'FAKE']:
    path = f'ML_Dataset/KAGGLE/AUDIO/{folder}'
    if not os.path.exists(path): continue
    for f in os.listdir(path)[:2]:
        p = os.path.join(path, f)
        feat = extract_for_stacking(p)
        scaled = scaler.transform(feat)
        pred = model_stack.predict(scaled)[0]
        print(f'Truth: {folder}, Prediction: {pred}')

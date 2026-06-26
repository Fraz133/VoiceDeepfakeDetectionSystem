import tensorflow as tf
import librosa
import numpy as np
import os

model_cnn = tf.keras.models.load_model("models/voice_deepfake_cnn.h5")

def extract_for_cnn_3sec(file_path):
    y, sr = librosa.load(file_path, duration=3.0)
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-6)
    if mel_spec_db.shape[1] < 128:
        mel_spec_db = np.pad(mel_spec_db, ((0,0), (0, 128 - mel_spec_db.shape[1])))
    else:
        mel_spec_db = mel_spec_db[:, :128]
    return mel_spec_db.reshape(1, 128, 128, 1)

for folder in ['REAL', 'FAKE']:
    path = f'ML_Dataset/KAGGLE/AUDIO/{folder}'
    if not os.path.exists(path): continue
    for f in os.listdir(path)[:5]:
        p = os.path.join(path, f)
        feat = extract_for_cnn_3sec(p)
        pred = model_cnn.predict(feat, verbose=0)[0][0]
        print(f'Truth: {folder}, Prediction Score: {pred:.4f} -> {"FAKE" if pred > 0.5 else "REAL"}')

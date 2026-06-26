import os
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from datasets import Dataset, Audio, ClassLabel
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification, TrainingArguments, Trainer

# ==========================================
# 1. Configuration
# ==========================================
DATA_ROOT = Path("ML_Dataset/KAGGLE/AUDIO")
MODEL_ID = "facebook/wav2vec2-base" # The foundational pre-trained model
BATCH_SIZE = 4
EPOCHS = 5
LEARNING_RATE = 3e-5

def load_data():
    data = []
    real_dir = DATA_ROOT / "REAL"
    fake_dir = DATA_ROOT / "FAKE"
    
    if real_dir.exists():
        for f in os.listdir(real_dir):
            if f.endswith('.wav'): data.append({"audio": str(real_dir / f), "label": 0})
            
    if fake_dir.exists():
        for f in os.listdir(fake_dir):
            if f.endswith('.wav'): data.append({"audio": str(fake_dir / f), "label": 1})
            
    df = pd.DataFrame(data)
    if len(df) == 0:
        raise ValueError(f"No audio files found in {DATA_ROOT}")
        
    return df

print("Loading dataset...")
df = load_data()
dataset = Dataset.from_pandas(df)

# Convert label to ClassLabel
dataset = dataset.cast_column("label", ClassLabel(names=["REAL", "FAKE"]))

# ==========================================
# 2. Preprocessing
# ==========================================
print(f"Loading feature extractor from {MODEL_ID}...")
feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)

import librosa

def preprocess_function(examples):
    audio_arrays = []
    for path in examples["audio"]:
        # Load audio and resample to 16kHz
        y, _ = librosa.load(path, sr=16000, duration=3.0)
        audio_arrays.append(y)
        
    # Pad/truncate to 3 seconds (3 * 16000 = 48000 samples)
    inputs = feature_extractor(
        audio_arrays, 
        sampling_rate=16000, 
        max_length=48000, 
        truncation=True, 
        padding="max_length"
    )
    return inputs

print("Extracting features (this may take a minute)...")
encoded_dataset = dataset.map(preprocess_function, batched=True)

# Split into train/test (80/20)
encoded_dataset = encoded_dataset.train_test_split(test_size=0.2, stratify_by_column="label", seed=42)

# ==========================================
# 3. Model & Training
# ==========================================
print(f"Loading pre-trained model {MODEL_ID}...")
id2label = {0: "REAL", 1: "FAKE"}
label2id = {"REAL": 0, "FAKE": 1}

model = AutoModelForAudioClassification.from_pretrained(
    MODEL_ID, 
    num_labels=2,
    label2id=label2id,
    id2label=id2label,
)

training_args = TrainingArguments(
    output_dir="./hf_deepfake_model",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=4,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    warmup_steps=10,
    logging_steps=1,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    report_to="none" # Disable logging to external services
)

def compute_metrics(eval_pred):
    predictions = np.argmax(eval_pred.predictions, axis=1)
    accuracy = (predictions == eval_pred.label_ids).mean()
    return {"accuracy": accuracy}

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded_dataset["train"],
    eval_dataset=encoded_dataset["test"],
    processing_class=feature_extractor,
    compute_metrics=compute_metrics,
)

print("Starting Fine-Tuning...")
trainer.train()

print("Saving fine-tuned model...")
os.makedirs("models", exist_ok=True)
trainer.save_model("models/voice_deepfake_hf")
print("Done! You can now download the 'models/voice_deepfake_hf' folder.")

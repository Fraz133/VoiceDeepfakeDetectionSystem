# Voice Deepfake Detection System

A comprehensive AI-powered system for detecting voice deepfakes and synthetic audio using ensemble machine learning models. This project combines PyTorch CNN and Hugging Face transformer models to achieve high accuracy in identifying spoofed audio.

## Project Overview

AuraGuard AI is a voice authenticity detection system that analyzes audio samples to determine whether they are real human voices or AI-generated deepfakes. The system uses an ensemble approach combining:

- **PyTorch CNN Model**: MobileNetV3-based architecture trained on mel-spectrograms
- **Hugging Face Model**: Pre-trained Wav2Vec2 model fine-tuned for deepfake detection
- **Confidence Calibration**: Applied to prevent overconfident predictions

## Features

- Real-time voice recording via browser
- Audio file upload support (WAV, MP3, OGG, M4A, FLAC)
- Dual-model ensemble prediction
- Confidence scoring with calibration
- Modern glass-morphism UI design
- RESTful API backend with FastAPI
- Live waveform visualization
- Model status monitoring

## Project Structure

```
Voice_Deepfake_Project/
├── main.py                      # FastAPI backend server
├── train_pytorch_cnn.py         # PyTorch CNN training script
├── train_hf_finetune.py         # Hugging Face model fine-tuning
├── kaggle_training_script.py    # Kaggle-optimized training script
├── test_cnn.py                  # CNN model testing
├── test_stacking.py             # Stacking model testing
├── extract.py                   # Jupyter notebook code extractor
├── extracted_notebook.py        # Extracted notebook code
├── notebook_code.py            # Empty placeholder
├── setup_env.ps1                # Windows environment setup script
├── requirements.txt             # Python dependencies
├── static/
│   ├── index.html              # Frontend HTML
│   ├── app.js                  # Frontend JavaScript
│   └── style.css               # Frontend styling
└── models/                      # Trained models directory (gitignored)
```

## Technology Stack

### Backend
- **FastAPI**: Web framework for API endpoints
- **PyTorch**: Deep learning framework for CNN model
- **Hugging Face Transformers**: Pre-trained audio models
- **Librosa**: Audio processing and feature extraction
- **Scikit-learn**: Machine learning utilities
- **XGBoost/LightGBM**: Gradient boosting models
- **Uvicorn**: ASGI server

### Frontend
- **HTML5/CSS3**: Modern web technologies
- **Vanilla JavaScript**: No framework dependencies
- **Web Audio API**: Browser-based audio recording
- **Canvas API**: Real-time waveform visualization

### Models
- **MobileNetV3**: CNN backbone for spectrogram analysis
- **Wav2Vec2**: Transformer-based audio classification
- **MelodyMachine/Deepfake-audio-detection-V2**: Pre-trained HF model

## Installation

### Prerequisites
- Python 3.10 or higher (3.12 recommended)
- pip package manager
- For Windows: PowerShell for setup script

### Setup Steps

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Use the automated setup script for Windows:
```powershell
powershell -ExecutionPolicy Bypass -File setup_env.ps1
```

4. Ensure you have trained models in the `models/` directory:
   - `best_deepfake_cnn.pth` - PyTorch CNN model
   - Or train your own using the provided training scripts

## Usage

### Starting the Server

Run the FastAPI backend:
```bash
python main.py
```

The server will start on `http://0.0.0.0:8000`

### Accessing the Web Interface

Open your browser and navigate to:
```
http://localhost:8000
```

### Using the Application

1. **Record Voice**: Click the record button to capture live audio (up to 30 seconds)
2. **Upload File**: Switch to the upload tab and select an audio file
3. **Analyze**: Click "Analyze Voice Identity" to process the audio
4. **View Results**: See the ensemble prediction with confidence scores

### API Endpoints

#### GET /status
Check model loading status:
```json
{
  "stacking_loaded": true,
  "hf_model_loaded": true,
  "hf_model_id": "MelodyMachine/Deepfake-audio-detection-V2",
  "python_version": "3.12.0"
}
```

#### POST /predict
Submit audio for analysis:
- **Input**: Multipart form data with audio file
- **Output**: JSON with prediction results
```json
{
  "stacking_result": "FAKE",
  "stacking_confidence": 78.5,
  "hf_result": "FAKE",
  "hf_confidence": 82.3,
  "final_verdict": "SPOOFED",
  "confidence_score": "78.5%",
  "confidence_pct": 78.5
}
```

## Training Models

### Train PyTorch CNN Model

```bash
python train_pytorch_cnn.py
```

This script:
- Loads audio from `ML_Dataset/KAGGLE/AUDIO/` (REAL and FAKE subdirectories)
- Creates mel-spectrograms with 64 mel bands
- Trains MobileNetV3 for 10 epochs
- Saves best model to `models/voice_deepfake_pytorch.pt`

### Train Hugging Face Model

```bash
python train_hf_finetune.py
```

This script:
- Fine-tunes facebook/wav2vec2-base on your dataset
- Uses Hugging Face Trainer API
- Saves model to `models/voice_deepfake_hf/`

### Kaggle Training Script

For training on Kaggle GPUs:
```bash
python kaggle_training_script.py
```

Optimized for:
- Kaggle T4 GPUs
- Large datasets (up to 30,000 samples)
- 128 mel spectrograms
- 8 training epochs

## Model Architecture

### PyTorch CNN Model
- **Backbone**: MobileNetV3 Large (pre-trained on ImageNet)
- **Input**: 3-channel mel-spectrogram (64 mels, 3 seconds)
- **Features**: Attention pooling over time dimension
- **Output**: Binary classification (REAL/FAKE)
- **Normalization**: Min-max per spectrogram

### Hugging Face Model
- **Base**: Wav2Vec2 pre-trained model
- **Fine-tuned**: On deepfake detection dataset
- **Input**: Raw audio at 16kHz
- **Output**: Binary classification with confidence scores

## Audio Processing Pipeline

1. **Loading**: Audio loaded at 16kHz sample rate
2. **Preprocessing**: 
   - Skip first 5 seconds (to avoid silence)
   - Limit to 5 seconds duration
   - Convert to mono if stereo
3. **Feature Extraction**:
   - Mel-spectrogram conversion
   - Log-amplitude transformation
   - Min-max normalization
4. **Prediction**: Both models process independently
5. **Ensemble**: Combined verdict using confidence thresholds

## Confidence Calibration

The system applies confidence calibration to prevent overconfident predictions:
- Raw scores are compressed using square-root transformation
- Maximum confidence capped at 88%
- Ensures realistic uncertainty representation

## Performance Metrics

- **PyTorch CNN**: ~98% validation accuracy on 30,000 samples
- **Hugging Face Model**: ~92.8% accuracy on ASVspoof 2021
- **Ensemble Approach**: Improved detection of replay attacks

## Dataset Requirements

For training, organize your data as:
```
ML_Dataset/KAGGLE/AUDIO/
├── REAL/
│   ├── sample1.wav
│   ├── sample2.wav
│   └── ...
└── FAKE/
    ├── fake1.wav
    ├── fake2.wav
    └── ...
```

Supported formats: WAV, MP3, FLAC, OGG

## Troubleshooting

### Model Loading Errors
- Ensure `models/best_deepfake_cnn.pth` exists
- Check PyTorch and timm are installed correctly
- Verify model architecture matches training configuration

### Hugging Face Model Issues
- Requires internet connection for first-time download
- Check transformers and torch installations
- Model ID: `MelodyMachine/Deepfake-audio-detection-V2`

### Audio Processing Errors
- Ensure audio files are not corrupted
- Check sample rate compatibility (16kHz recommended)
- Verify librosa and soundfile installations

### Frontend Issues
- Check browser console for JavaScript errors
- Ensure backend server is running
- Verify CORS settings in FastAPI

## Dependencies

See `requirements.txt` for complete list:
- fastapi>=0.100.0
- uvicorn>=0.23.0
- librosa>=0.10.0
- torch>=2.0.0
- transformers>=4.30.0
- scikit-learn>=1.3.0
- xgboost>=2.0.0
- lightgbm>=4.0.0
- timm (for MobileNetV3)

## System Requirements

- **CPU**: Modern multi-core processor
- **RAM**: 8GB minimum, 16GB recommended
- **GPU**: Optional but recommended for training (CUDA-compatible)
- **Storage**: 5GB+ for models and datasets
- **OS**: Windows 10/11, Linux, or macOS

## License

This project is for educational and research purposes. Please ensure you have appropriate rights to any audio files you process.

## Contributing

Contributions are welcome. Areas for improvement:
- Additional model architectures
- Enhanced audio preprocessing
- Multi-language support
- Real-time streaming analysis
- Mobile application development

## Acknowledgments

- Hugging Face for pre-trained models
- PyTorch team for the deep learning framework
- ASVspoof challenge for dataset benchmarks
- Librosa community for audio processing tools

## Contact

For questions or issues, please open an issue in the repository or contact the development team.

## Version History

- **v1.0**: Initial release with PyTorch CNN and Hugging Face ensemble
- Added confidence calibration
- Implemented modern web interface
- Added Kaggle training optimization

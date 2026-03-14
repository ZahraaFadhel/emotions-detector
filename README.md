# Emotions Detector

A CNN-based facial emotion recognition system trained on the FER2013 dataset. Classifies 7 emotions (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral) and supports real-time webcam detection.

## Setup

### 1. Create and activate virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download dataset
Download from `https://assets.01-edu.org/ai-branch/project3/emotions-detector.zip`, unzip, and place the CSV files into `data/`:
```
data/
├── train.csv
├── test.csv
└── test_with_emotions.csv
```

## Usage

### Preprocess (video test)
Extract face crops from a video to verify preprocessing:
```bash
# Place your video at results/preprocessing_test/input_video.mp4, then:
python scripts/preprocess.py
```
Outputs:
- 48x48 grayscale face crops as `results/preprocessing_test/image0.png` ... `imageN.png`
- Emotion labels JSON at `results/preprocessing_test/detected_emotions.json`

`detected_emotions.json` format:
```json
[
	{
		"image_name": "image0.png",
		"emotion": "Neutral",
		"confidence": 0.5698
	}
]
```

### Train
```bash
python scripts/train.py
```
Trains a VGG-style CNN (V2: wider with L2 regularization) with heavy data augmentation via tf.data pipeline, and callbacks (EarlyStopping on val_accuracy, ReduceLROnPlateau, ModelCheckpoint, TensorBoard). Saves:
- `results/model/final_emotion_model.keras` — trained model
- `results/model/final_emotion_model_arch.txt` — architecture summary
- `results/model/learning_curves.png` — train/val loss & accuracy plots
- `results/model/training_history.json` — epoch-by-epoch metrics

### TensorBoard
```bash
tensorboard --logdir=./logs
```

### Evaluate (test accuracy)
```bash
python scripts/predict.py
```
Output: `Accuracy on test set: 68%`

### Validation Analysis
```bash
python scripts/validation_loss_accuracy.py
```
Generates confusion matrix, per-class accuracy chart, and training history curves.

### Live Stream Prediction
```bash
python scripts/predict_live_stream.py
```
Opens webcam (or falls back to `results/preprocessing_test/input_video.mp4`) and prints real-time predictions:
```
Reading video stream ...
Preprocessing ...
11:11:11s : Happy , 73%
```
The preview window overlays:
- A face bounding box
- The detected emotion + confidence at the top-left of the box
- Emotion-specific colors for both box and label (e.g. Happy=gold, Angry=red, Sad=blue)

Press `q` to quit.

## Model Architecture — VGG-style CNN V2 (Wider + L2 Regularization)

The final model is a VGG-style CNN with 4 convolutional blocks of increasing depth, followed by a fully-connected classifier. All convolutional and dense layers use L2 weight regularization (λ = 1e-4).

### Architecture Diagram

```
Input(48×48×1)
│
├─ Block 1: Conv2D(64,3×3,L2) → BN → ReLU → Conv2D(64,3×3,L2) → BN → ReLU → MaxPool(2×2) → Dropout(0.25)
│  Output: 24×24×64
│
├─ Block 2: Conv2D(128,3×3,L2) → BN → ReLU → Conv2D(128,3×3,L2) → BN → ReLU → MaxPool(2×2) → Dropout(0.25)
│  Output: 12×12×128
│
├─ Block 3: Conv2D(256,3×3,L2) → BN → ReLU → Conv2D(256,3×3,L2) → BN → ReLU → MaxPool(2×2) → Dropout(0.25)
│  Output: 6×6×256
│
├─ Block 4: Conv2D(512,3×3,L2) → BN → ReLU → Conv2D(512,3×3,L2) → BN → ReLU → MaxPool(2×2) → Dropout(0.25)
│  Output: 3×3×512
│
├─ Flatten (4608)
├─ Dense(512,L2) → BN → ReLU → Dropout(0.5)
├─ Dense(256,L2) → BN → ReLU → Dropout(0.5)
└─ Dense(7, softmax)
```

**Total parameters: ~7.2M**

### Key Design Choices

| Component | Choice | Why |
|-----------|--------|-----|
| **Filter progression** | 64→128→256→512 | Early layers capture edges/textures, deeper layers capture expression-specific patterns (smile curves, furrowed brows). Wider Block 4 (512) gives capacity to distinguish confusable emotions (Fear vs. Surprise). |
| **L2 regularization** (1e-4) | All Conv2D + Dense layers | Prevents large weights, reduces overfitting on the noisy FER2013 dataset (~28k images). Works synergistically with Dropout. |
| **BatchNormalization** | After every Conv2D/Dense | Stabilizes training, enables higher learning rate (0.001), acts as implicit regularizer. |
| **Dropout** | 0.25 (conv), 0.5 (FC) | Mild dropout in conv blocks preserves spatial info; aggressive dropout in FC layers prevents memorization. |
| **Two FC layers** (512→256) | Larger classifier head | Provides sufficient capacity for 7-class discrimination with strong regularization. |
| **No class weights** | Removed after experimentation | Class weights destabilized training (val_accuracy crashed). L2 + heavy augmentation handle generalization instead. |

### Data Augmentation (tf.data pipeline)

Applied on-the-fly during training:
- **Random horizontal flip** — faces are roughly symmetric
- **Random crop** (pad 6px + crop back to 48×48) — simulates translation variation
- **Random brightness** (±15%) — simulates lighting conditions
- **Random contrast** (0.8–1.2×) — simulates camera quality differences
- **Gaussian noise** (σ=0.03) — robustness to noisy webcam feeds

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam, lr=0.001 |
| Loss | Categorical Crossentropy |
| Batch Size | 64 |
| Max Epochs | 120 |
| EarlyStopping | val_accuracy, patience=12 |
| ReduceLROnPlateau | val_loss, factor=0.5, patience=4 |
| ModelCheckpoint | val_accuracy (save best) |
| TensorBoard | `./logs` |

### Iteration History

| Version | Changes | Result |
|---------|---------|--------|
| V1 (baseline) | 64→128→256→256, Dense(256), no L2, LR=0.0001, class weights | ~32% val acc, class weights destabilized training |
| **V2 (final)** | 64→128→256→**512**, Dense(512→256), **L2(1e-4)**, LR=**0.001**, no class weights, heavy augmentation | **65%+ test accuracy** |
| V3 (ResNet) | Skip connections, GAP, label smoothing, cosine decay | Competitive but more complex; V2 chosen for simplicity |

## Project Structure

```
├── data/                   # FER2013 CSV files
├── results/
│   ├── model/              # Trained model + artifacts
│   └── preprocessing_test/ # Video preprocessing test outputs
├── scripts/
│   ├── preprocess.py       # Data loading, augmentation, face detection
│   ├── train.py            # Model building and training
│   ├── predict.py          # Test set evaluation
│   ├── validation_loss_accuracy.py  # Detailed validation analysis
│   └── predict_live_stream.py       # Real-time webcam prediction
├── logs/                   # TensorBoard logs
├── requirements.txt
└── README.md
```
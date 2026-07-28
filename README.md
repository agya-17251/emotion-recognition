# Face Emotion Recognition

Real-time face emotion recognition using **Python**, **OpenCV**, and **TensorFlow/Keras**. Detect multiple faces from a webcam feed, classify seven emotions, and display confidence scores with live FPS.

## Features

- Live webcam emotion detection
- Multiple face support
- Seven emotion classes: Happy, Sad, Angry, Surprise, Fear, Neutral, Disgust
- Green bounding boxes around detected faces
- Emotion label and confidence percentage above each face
- On-screen FPS counter
- Press **Q** to quit
- Graceful handling when no face is detected
- Auto-download of missing model and Haar cascade files on first run

## Project Structure

```
emotion_recognition/
├── app.py                              # Main application entry point
├── detect.py                           # Face detection + emotion pipeline
├── model.py                            # Keras CNN loader and predictor
├── utils.py                            # Helpers, FPS, drawing, asset download
├── requirements.txt                    # Python dependencies
├── README.md                           # This file
├── models/
│   └── emotion_model.h5                # Pre-trained weights (auto-downloaded)
└── haarcascade_frontalface_default.xml # OpenCV face detector (auto-downloaded)
```

## Requirements

- Python 3.9+
- Webcam
- Linux, macOS, or Windows

## Installation

### 1. Clone or navigate to the project

```bash
cd ~/emotion_recognition
```

### 2. Create a virtual environment (recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the application

```bash
python app.py
```

On first launch, the app automatically downloads:

- `models/emotion_model.h5` — pre-trained CNN weights ([GSNCodes FER2013 model](https://github.com/GSNCodes/Emotion-Detection-FER2013))
- `haarcascade_frontalface_default.xml` — OpenCV Haar cascade for face detection

If you prefer to download them manually:

```bash
mkdir -p models
curl -L -o models/emotion_model.h5 \
  https://github.com/GSNCodes/Emotion-Detection-FER2013/raw/master/emotion_detection_model.h5
curl -L -o haarcascade_frontalface_default.xml \
  https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml
```

## Usage

1. Start the app with `python app.py`.
2. Look at the webcam window.
3. Each detected face shows a green box, emotion label, and confidence.
4. FPS is shown in the top-left corner.
5. Press **Q** to exit.

## How the Emotion Model Works

### Pipeline overview

```
Webcam Frame
    ↓
Grayscale Conversion
    ↓
Haar Cascade Face Detection (multiple faces)
    ↓
Crop & Resize each face to 48×48
    ↓
Resize to 48×48 grayscale (pixel values 0–255)
    ↓
CNN (Convolutional Neural Network)
    ↓
Softmax → 7 emotion probabilities
    ↓
Display highest-confidence emotion
```

### Face detection (OpenCV)

The app uses a **Haar Cascade Classifier** (`haarcascade_frontalface_default.xml`) to find face regions quickly. Haar cascades scan the image at multiple scales and return bounding boxes `(x, y, width, height)` for each face.

### Emotion classification (TensorFlow/Keras)

Each cropped grayscale face is resized to **48×48 pixels** and fed into a **Convolutional Neural Network (CNN)** trained on the [FER2013](https://www.kaggle.com/datasets/msambare/fer2013) dataset.

**CNN architecture:**

| Layer | Description |
|-------|-------------|
| Conv2D (64 filters) × 2 | Learns edges and local facial features |
| MaxPooling + Dropout | Reduces spatial size, prevents overfitting |
| Conv2D (128 filters) × 2 | Learns higher-level facial structures |
| Flatten + Dense (512, 256) | Combines features for classification |
| Dense (7) + Softmax | Outputs probability for each emotion |

**Emotion classes (bundled model order):**

| Index | Emotion |
|-------|---------|
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Neutral |
| 5 | Sad |
| 6 | Surprise |

The model returns a probability distribution over these seven classes. The class with the highest probability is shown as the predicted emotion along with its confidence score.

### Real-time performance

To maintain **20+ FPS**:

- Webcam resolution is capped at 640×480
- Face detection runs on grayscale frames (faster than color)
- The CNN predicts on small 48×48 inputs
- `model.predict(..., verbose=0)` avoids logging overhead

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Webcam not opening | Close other apps using the camera; try a different USB port |
| Model file missing | Run the app again (auto-download) or use the manual curl commands above |
| Low FPS | Reduce webcam resolution in `app.py`; close heavy background apps |
| Wrong predictions | Improve lighting; face the camera directly; see accuracy tips below |

## Suggestions for Improving Accuracy

1. **Lighting** — Use even, front-facing light. Avoid strong shadows or backlighting.
2. **Face alignment** — Look directly at the camera; keep your face centered in the frame.
3. **Distance** — Stay close enough that your face fills a reasonable portion of the box.
4. **Better face detector** — Replace Haar cascades with **MediaPipe** or a **DNN face detector** for more robust boxes.
5. **Data augmentation** — Retrain with rotation, flip, brightness, and contrast augmentation.
6. **Transfer learning** — Fine-tune **MobileNet**, **EfficientNet**, or **ResNet** on FER2013 or AffectNet.
7. **Temporal smoothing** — Average predictions over the last 5–10 frames to reduce flicker.
8. **Larger training set** — Combine FER2013 with CK+, RAF-DB, or AffectNet for better generalization.
9. **Class balancing** — FER2013 is imbalanced (e.g., Disgust has fewer samples); use weighted loss or oversampling.
10. **Post-processing** — Apply confidence thresholding; show "Uncertain" when max probability is below ~50%.

## License

This project is provided for educational purposes. The pre-trained model weights are from the open-source [Emotion-Detection-FER2013](https://github.com/GSNCodes/Emotion-Detection-FER2013) repository.

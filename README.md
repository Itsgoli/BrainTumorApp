# NeuroVision

NeuroVision is a brain MRI classification project that I developed,
covering model training, evaluation, and desktop application development.

I trained the classifier using pretrained **MobileNetV2** and built
the application with **PyQt6** and **TensorFlow/Keras**.

## Features

- Classifies images as **Glioma, Meningioma, No tumor, or Pituitary tumor**
- Displays an image preview, predicted class, and confidence scores
- Shows evaluation metrics and a confusion matrix in a separate window

## Download and Run

**Python and VS Code are not required.**

Open **Releases** and download both files:

- **NeuroVision-Windows.zip** — Windows application
- **NeuroVision-Test-Dataset.zip** — Complete provided test dataset

Extract both ZIP files.

Open the application folder and double-click **NeuroVision.exe**.
Keep `_internal` beside the executable.

Downloading the source project is not required.

## Test an Image

Use only images from the provided test dataset.
This demonstration is not intended for personal MRI scans or images
from other datasets.

1. Launch NeuroVision.
2. Click **Choose MRI image**.
3. Navigate to the extracted test dataset.
4. Open a class folder and select an image.
5. Click **Analyze image**.
6. View the predicted class and confidence scores.

Supported formats: **JPG, JPEG, PNG**.

Click **Model performance** to view recorded evaluation metrics
and the confusion matrix.

## Evaluation

**Accuracy: 97.57% on the selected test set of 1,525 images.**

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Glioma | 0.9839 | 0.9414 | 0.9621 |
| Meningioma | 0.9439 | 0.9675 | 0.9556 |
| No tumor | 0.9975 | 1.0000 | 0.9988 |
| Pituitary | 0.9802 | 0.9875 | 0.9839 |

## Main Files

- `main.py`: Interface and background processing
- `predictor.py`: Model loading, preprocessing, and prediction
- `NeuroVision.spec`: Windows packaging settings
- `dataset/Testing/`: Test images

## Intended Use

Developed for educational and research purposes.
Predictions are not medical diagnoses.

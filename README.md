# 🏷️ Price Tag Detector

## 📘 Overview

This project is an **Automated Price Tag Detection System** built using **YOLOv8**.
It detects and localizes price tags in images, enabling automation for retail shelf management or price auditing tasks.

---

## ⚙️ Project Structure

```
price-tag-detector/
│
├── model/
│   └── price_tag.pt               # Trained YOLOv8 model
│
├── dataset/
│   ├── train/                     # Training images and labels
│   ├── val/                       # Validation images and labels
│   ├── test/                      # Test images and labels
│   └── data.yaml                  # Dataset configuration
│
├── results/
│      ├── detections
|      ├──evaluation/               # Evaluation results (metrics, JSON, images)
│                 └──val
├── detect.py                      # Script for running detections
├── evaluate.py                    # Script for evaluating model performance
└── README.md                      # Project documentation
```

---

## 🚀 Installation

### 1️⃣ Create and activate virtual environment

```bash
python -m venv .venv
source .venv/bin/activate    # for macOS/Linux
# .venv\Scripts\activate      # for Windows
```

### 2️⃣ Install dependencies

```bash
pip install ultralytics opencv-python numpy
```

---

## 🧠 Model Evaluation

To evaluate model performance on the **test set**, run:

```bash
python evaluate.py
```

Results will be saved in:

```
results/evaluation/
```

**Example Output:**

```
Precision: 0.91
Recall: 0.93
mAP@50: 0.94
mAP@50-95: 0.81
```

---

## 🔍 Detection

To test the model on custom images:

```bash
python detect.py --source path/to/your/image.jpg
```

Detected images will be saved in:

```
results/detection/
```

---

## 📊 Performance Summary

| Metric    | Score    |
| --------- | -------- |
| Precision | **0.91** |
| Recall    | **0.93** |
| mAP@50    | **0.94** |
| mAP@50-95 | **0.81** |

---

## 🧾 Notes

* The dataset was custom-labeled for price tag detection.
* Evaluation results are based on **test** split defined in `data.yaml`.
* Model used: `YOLOv8n` trained on `pricetag` dataset.

---


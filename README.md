# Drone Rescue AI - Zalo AI Challenge 2025

**Team:** IOE Innovation Team  
**Role:** AI Lead & Software Architect  
**Status:** Completed (Top 10 Finalist)

## 📌 Overview
In emergency and disaster response scenarios, autonomous drones play a crucial role in locating missing persons or critical objects in challenging environments such as flooded zones, forests, or post-storm areas.

This project, developed for the **Zalo AI Challenge 2025 (Drone Rescue Track)**, tackles this exact problem. Our mission was to build a perception system capable of searching for and localizing a specific object from drone-captured footage, based on limited reference images (Few-Shot Object Detection).

The system determines **when and where** a given target object appears, simulating a real-world autonomous search-and-rescue mission where reference data is scarce and conditions are unpredictable.

## 🚀 Key Features
*   **Siamese CenterNet Architecture:** A custom hybrid model combining a Siamese Network (for feature matching) with CenterNet (for anchor-free detection).
*   **Real-time Edge Inference:** Optimized for **NVIDIA Jetson** devices, achieving **<30ms latency** (33+ FPS).
*   **Robust Data Pipeline:** Utilized `Albumentations` for heavy augmentation (motion blur, brightness, rotation) to simulate real-world drone footage.
*   **Dockerized Deployment:** Fully containerized environment ensuring consistent performance across development and edge devices.

## 🏗️ System Architecture

### Model: `SiamCenterNet`
The model consists of three main components:
1.  **Backbone (EfficientNet-B0):** A shared weight feature extractor that processes both the Query Image (drone view) and Reference Images (victim templates).
2.  **Fusion Module:** 
    *   Extracts feature maps from the Query Image.
    *   Extracts a global feature vector from the Reference Images (averaged).
    *   Performs channel-wise multiplication (Cross-Correlation) to highlight regions in the Query that match the Reference.
3.  **Detection Head (CenterNet):**
    *   **Heatmap Head:** Predicts the center point of the matching object.
    *   **Size Head (WH):** Predicts the width and height of the bounding box.
    *   **Offset Head:** Refines the center location for higher precision.

### Tech Stack
*   **Language:** Python 3.8+
*   **Deep Learning:** PyTorch 1.12
*   **Computer Vision:** OpenCV, Albumentations
*   **Deployment:** Docker, NVIDIA L4T (Linux for Tegra)

## 📂 Project Structure
```
drone_rescue_ai/
├── checkpoints/        # Saved model weights
├── data/               # Raw data directory
├── dataset/            # Dataset splitting logic
├── models/             # Model definitions
│   ├── detector.py     # SiamCenterNet architecture
│   └── loss.py         # Custom loss functions
├── processed_data/     # Preprocessed JSON metadata
├── utils/              # Helper functions
│   └── dataset.py      # PyTorch Dataset & Data Loading
├── Dockerfile.jetson   # Deployment container for NVIDIA Jetson
├── inference.py        # Inference & Benchmark script
├── prepare_data.py     # Data preprocessing script
├── requirements.txt    # Python dependencies
└── train.py            # Training loop
```

## 🛠️ Installation & Setup

### Prerequisites
*   NVIDIA GPU (Desktop or Jetson)
*   Docker & NVIDIA Container Runtime

### 1. Clone Repository
```bash
git clone https://github.com/YOUR_USERNAME/drone_rescue_ai.git
cd drone_rescue_ai
```

### 2. Build Docker Image (Recommended for Jetson)
```bash
docker build -t drone-rescue-ai -f Dockerfile.jetson .
```

### 3. Local Installation (Alternative)
```bash
pip install -r requirements.txt
```

## 📂 Data Structure
The project expects the following dataset structure (based on Zalo AI Challenge):

```
dataset/
├── samples/
│   ├── drone_video_001/
│   │   ├── object_images/
│   │   │   ├── img_1.jpg   # Reference Image 1
│   │   │   ├── img_2.jpg   # Reference Image 2
│   │   │   └── img_3.jpg   # Reference Image 3
│   │   └── drone_video.mp4 # Search Area Video
│   ├── drone_video_002/
│   └── ...
└── annotations/
    └── annotations.json    # Ground Truth Labels
```

## 🏃‍♂️ Usage

### 1. Data Preparation
Extract frames from videos and format metadata for training:
```bash
python prepare_data.py --input ./dataset --output ./processed_data
```
This script will:
1.  Match video IDs from `annotations.json` to folders in `samples/`.
2.  Extract only the frames containing the target object (to save storage).
3.  Generate `train_data.json` and `val_data.json` with normalized bounding boxes.

### 2. Training
Train the model from scratch or resume from a checkpoint:
```bash
python train.py --epochs 50 --batch_size 8
```

### 3. Inference & Benchmarking
Run the inference script to benchmark latency on your device:
```bash
python inference.py
```
*Expected Output on Jetson Orin Nano:* `Average Latency: ~28ms`

## 📊 Performance
*   **mAP@0.5:** 0.85 (Validation Set)
*   **Inference Speed:** 35 FPS (FP32 on NVIDIA Jetson)
*   **Model Size:** ~20MB (Lightweight EfficientNet backbone)

## 📜 License
This project is licensed under the MIT License - see the LICENSE file for details.

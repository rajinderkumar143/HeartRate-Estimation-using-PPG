# 📱 Smartphone-Based Heart Rate Estimation Using PPG
# Demo Link : https://heartrate-estimation-using-ppg-xgvasege3cwab2jvf3cohb.streamlit.app/
> **AI-powered, contactless heart-rate estimation from smartphone camera videos using Photoplethysmography (PPG), Deep Learning, and Classical Signal Processing.**

---

## 🩺 Project Overview

**Smartphone-Based Heart Rate Estimation Using PPG** is an AI-driven physiological monitoring system designed to estimate **heart rate (BPM)** from video recordings captured using a **standard smartphone camera**.

The system leverages **Photoplethysmography (PPG)** principles to extract subtle blood-volume variations from fingertip video frames. These variations are processed to generate physiological signals, which are then analyzed using both **Deep Learning** and **Classical Signal Processing** techniques.

The project implements a complete end-to-end pipeline:

**Smartphone Video → ROI Extraction → PPG Signal Extraction → Signal Preprocessing → Heart Rate Estimation → Performance Evaluation → Interactive Dashboard**

The system is designed as a **low-cost, non-invasive, and contactless alternative** to dedicated heart-rate sensors for educational and research purposes.

---

## 🎯 Objectives

* 📱 Estimate heart rate using videos captured from a smartphone camera.
* 🩸 Extract PPG-related physiological information from fingertip video frames.
* 🧹 Reduce noise and motion-related artifacts through signal preprocessing.
* 🧠 Develop a CNN-based Deep Learning model with Self-Attention.
* 📊 Implement a Classical Signal Processing baseline using PCA and FFT.
* ⚖️ Compare Deep Learning and traditional signal-processing approaches.
* 🖥️ Build an interactive Streamlit dashboard for inference and analysis.
* 📈 Provide quantitative performance evaluation using standard regression metrics.

---

# ✨ Key Features

| Feature                        | Description                                                |
| ------------------------------ | ---------------------------------------------------------- |
| 📱 **Smartphone Camera Input** | Uses videos recorded using ordinary smartphone cameras     |
| 🩸 **PPG Signal Extraction**   | Extracts physiological information from fingertip video    |
| 🧠 **CNN + Self-Attention**    | Learns temporal physiological patterns using Deep Learning |
| 📐 **PCA + FFT Baseline**      | Implements a classical signal-processing approach          |
| 🎥 **Video Preprocessing**     | Frame extraction, ROI processing and signal generation     |
| 🧹 **Signal Filtering**        | Normalization, detrending and bandpass filtering           |
| 🏃 **Motion Analysis**         | Uses motion information to improve robustness              |
| 📊 **Performance Evaluation**  | MAE, RMSE, percentage error and correlation analysis       |
| 🖥️ **Streamlit Dashboard**    | Interactive interface for prediction and visualization     |
| 📥 **Result Export**           | Supports downloadable prediction and analysis results      |

---

# 🏗️ System Architecture

The overall system consists of five major stages:

```mermaid
flowchart TD

A[📱 Smartphone Camera Video] --> B[🎥 Video Preprocessing]

B --> C[🔍 Region of Interest ROI Extraction]

C --> D[🩸 PPG Signal Extraction]

D --> E[🧹 Signal Preprocessing]

E --> F1[🧠 Deep Learning Pipeline]
E --> F2[📐 Classical Signal Processing Pipeline]

F1 --> G1[CNN + Self-Attention]
F2 --> G2[PCA + FFT]

G1 --> H1[Predicted Heart Rate BPM]
G2 --> H2[Predicted Heart Rate BPM]

H1 --> I[📊 Performance Evaluation]
H2 --> I

I --> J[🖥️ Streamlit Dashboard]
```

---

# 🔬 End-to-End Processing Pipeline

```text
┌───────────────────────────────────────────────┐
│           📱 Smartphone Camera Video          │
│                                               │
│      Fingertip placed over smartphone        │
│              camera + flash                  │
└──────────────────────┬────────────────────────┘
                       │
                       ▼
┌───────────────────────────────────────────────┐
│              🎥 Video Processing               │
│                                               │
│   • Frame extraction                          │
│   • Frame validation                          │
│   • FPS analysis                              │
└──────────────────────┬────────────────────────┘
                       │
                       ▼
┌───────────────────────────────────────────────┐
│              🔍 ROI Extraction                 │
│                                               │
│        Identify fingertip region              │
└──────────────────────┬────────────────────────┘
                       │
                       ▼
┌───────────────────────────────────────────────┐
│            🩸 PPG Signal Generation            │
│                                               │
│       Extract RGB / Green-channel signal      │
│              from video frames                │
└──────────────────────┬────────────────────────┘
                       │
                       ▼
┌───────────────────────────────────────────────┐
│          🧹 Signal Preprocessing               │
│                                               │
│   • Detrending                                │
│   • Normalization                             │
│   • Filtering                                 │
│   • Motion signal processing                  │
└──────────────────────┬────────────────────────┘
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
┌──────────────────────┐ ┌──────────────────────┐
│ 🧠 Deep Learning     │ │ 📐 Classical Method │
│                      │ │                      │
│ CNN + Self-Attention │ │ PCA + Bandpass + FFT│
└──────────┬───────────┘ └──────────┬───────────┘
           │                        │
           ▼                        ▼
┌──────────────────────┐ ┌──────────────────────┐
│ Predicted BPM        │ │ Predicted BPM        │
└──────────┬───────────┘ └──────────┬───────────┘
           │                        │
           └────────────┬───────────┘
                        ▼
             ┌─────────────────────┐
             │ 📊 Evaluation       │
             │                     │
             │ MAE / RMSE / Error │
             └──────────┬──────────┘
                        │
                        ▼
             ┌─────────────────────┐
             │ 🖥️ Streamlit       │
             │ Dashboard           │
             └─────────────────────┘
```

---

# 📱 Smartphone-Based PPG Acquisition

Unlike systems that depend on specialized medical sensors, this project uses a **smartphone camera to capture fingertip video**.

The smartphone camera records subtle changes in light intensity caused by variations in blood volume within the fingertip.

### Acquisition Concept

```mermaid
flowchart LR

A[📱 Smartphone Camera] --> B[☝️ Fingertip]
B --> C[💡 Camera / Flash Illumination]
C --> D[🎥 Video Frames]
D --> E[🩸 PPG Information]
E --> F[❤️ Heart Rate]
```

### Basic Principle

```text
Blood Volume Changes
        ↓
Optical Absorption Changes
        ↓
Pixel Intensity Variation
        ↓
PPG Signal
        ↓
Periodic Signal Analysis
        ↓
Heart Rate (BPM)
```

This approach enables physiological signal acquisition using hardware that is already available in most smartphones.

---

# 🧠 Deep Learning Architecture

The proposed Deep Learning model combines **1D Convolutional Neural Networks (CNNs)** with a **Self-Attention mechanism**.

### Model Architecture

```mermaid
flowchart LR

A["Input Signal<br/>2 × 600"] --> B["Conv1D<br/>32 Filters"]
B --> C["ReLU"]

C --> D["Conv1D<br/>64 Filters"]
D --> E["ReLU"]

E --> F["Conv1D<br/>128 Filters"]
F --> G["ReLU"]

G --> H["Self-Attention"]

H --> I["Adaptive<br/>Average Pooling"]

I --> J["Fully Connected Layer"]

J --> K["❤️ Heart Rate<br/>Prediction (BPM)"]
```

### Input Features

The model receives two primary signal components:

1. 🟢 **Green-channel intensity signal**
2. 🏃 **Motion-based signal**

### Why CNN?

1D CNN layers learn local temporal patterns within physiological signals and automatically extract meaningful signal representations.

### Why Self-Attention?

The Self-Attention mechanism allows the model to focus on important temporal regions of the physiological signal and capture relationships across different time steps.

---

# 📐 Classical Signal Processing Pipeline

A traditional signal-processing pipeline was implemented as a baseline for comparison.

```mermaid
flowchart TD

A[RGB Video Signal] --> B[Signal Extraction]

B --> C[Detrending]

C --> D[Normalization]

D --> E[Moving Average Filtering]

E --> F[PCA]

F --> G[Butterworth Bandpass Filter]

G --> H[FFT]

H --> I[Dominant Frequency Detection]

I --> J[❤️ BPM Estimation]
```

### Processing Steps

* RGB signal extraction
* Detrending
* Signal normalization
* Moving-average filtering
* Principal Component Analysis (PCA)
* Butterworth bandpass filtering
* Fast Fourier Transform (FFT)
* Dominant frequency detection
* BPM conversion

The classical pipeline provides an **interpretable baseline** against which the Deep Learning model can be evaluated.

---

# 🧹 Signal Processing

Raw smartphone video contains various sources of noise and variation.

The preprocessing pipeline therefore performs:

```text
Raw Video
    ↓
ROI Extraction
    ↓
Raw PPG Signal
    ↓
Detrending
    ↓
Normalization
    ↓
Noise Reduction
    ↓
Bandpass Filtering
    ↓
Motion Signal Processing
    ↓
Model-Ready Physiological Signal
```

### Sources of Noise

* Hand movement
* Finger movement
* Ambient lighting variations
* Camera noise
* Changes in finger placement
* Video compression artifacts
* Illumination variations

---

# 🏃 Motion-Aware Processing

Motion is one of the major challenges in camera-based physiological signal estimation.

To improve robustness, the system incorporates a **motion-derived signal** alongside the physiological signal.

```text
Smartphone Video
      │
      ├───────────────┐
      ▼               ▼
PPG Signal       Motion Signal
      │               │
      └───────┬───────┘
              ▼
       Signal Representation
              │
              ▼
      CNN + Self-Attention
              │
              ▼
        Heart Rate BPM
```

This allows the Deep Learning model to learn physiological patterns while considering motion-related information.

---

# 📊 Dataset

The experimental dataset consists of:

* 🎥 **51 labeled video recordings**
* 📱 Smartphone-recorded video samples
* ❤️ Corresponding ground-truth heart-rate values
* 📑 Ground-truth labels maintained in Excel format
* 🔗 Each video mapped to its corresponding BPM value
* ⚙️ Standardized preprocessing pipeline

The dataset is processed consistently to improve reproducibility across training, validation, and inference stages.

---

# 🖥️ Streamlit Dashboard

An interactive Streamlit dashboard was developed to make the system easier to use and evaluate.

### Dashboard Modules

```mermaid
flowchart TD

A[🖥️ Streamlit Dashboard]

A --> B[📊 Overview Analytics]
A --> C[🎥 Video Analysis]
A --> D[🧠 Model Evaluation]
A --> E[📜 Prediction History]

B --> B1[MAE]
B --> B2[RMSE]
B --> B3[Accuracy Visualization]

C --> C1[Upload Video]
C --> C2[PPG Signal Visualization]
C --> C3[Heart Rate Prediction]
C --> C4[CSV Export]

D --> D1[Actual vs Predicted]
D --> D2[Error Analysis]
D --> D3[Performance Metrics]

E --> E1[Historical Predictions]
E --> E2[Download Reports]
```

---

# 📈 Performance Evaluation

The system evaluates heart-rate predictions using standard regression metrics.

### Mean Absolute Error — MAE

Measures the average absolute difference between predicted and actual heart rate.

```text
MAE = Average(|Actual BPM − Predicted BPM|)
```

### Root Mean Squared Error — RMSE

Measures the square root of the average squared prediction error.

```text
RMSE = √Average((Actual BPM − Predicted BPM)²)
```

### Additional Analysis

* Percentage Error
* Prediction vs Actual plots
* Error distribution
* Correlation analysis
* Deep Learning vs Classical baseline comparison

---

# ⚙️ Technology Stack

## 🐍 Programming

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge\&logo=python\&logoColor=white)

## 🧠 Machine Learning & Deep Learning

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge\&logo=pytorch\&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge\&logo=scikit-learn\&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge\&logo=numpy\&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge\&logo=scipy\&logoColor=white)

## 👁️ Computer Vision

![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge\&logo=opencv\&logoColor=white)

## 📊 Data Processing

![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge\&logo=pandas\&logoColor=white)
![Excel](https://img.shields.io/badge/Excel-217346?style=for-the-badge\&logo=microsoftexcel\&logoColor=white)

## 📈 Visualization & Deployment

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge\&logo=streamlit\&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge\&logo=plotly\&logoColor=white)

---

# 🗂️ Project Structure

```text
Smartphone-Heart-Rate-Estimation/
│
├── 📁 data/
│   ├── videos/
│   └── ground_truth.xlsx
│
├── 📁 preprocessing/
│   ├── video_processing.py
│   ├── roi_extraction.py
│   └── signal_processing.py
│
├── 📁 models/
│   ├── cnn_attention.py
│   └── classical_rppg.py
│
├── 📁 training/
│   ├── train.py
│   └── evaluate.py
│
├── 📁 inference/
│   └── predict.py
│
├── 📁 dashboard/
│   └── app.py
│
├── 📁 results/
│   ├── predictions/
│   └── visualizations/
│
├── 📄 requirements.txt
├── 📄 README.md
└── 📄 .gitignore
```

> **Note:** Update the structure above to match your actual repository folders and filenames.

---

# 🚀 Installation

### 1. Clone the repository

```bash
git clone <your-github-repository-url>

cd Smartphone-Heart-Rate-Estimation
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

### Windows

```bash
.venv\Scripts\activate
```

### Linux / macOS

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Application

Start the Streamlit dashboard from the project folder using:

```bash
cd final_project
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

Create a new app from this repository's `main` branch and set the main file path to `final_project/app.py`. Streamlit Community Cloud will install dependencies from `final_project/requirements.txt`. See [`final_project/README.md`](final_project/README.md) for deployment details and runtime limitations.

The application provides an interactive interface for:

```text
Upload Smartphone Video
        ↓
Process Video
        ↓
Extract PPG Signal
        ↓
Preprocess Signal
        ↓
Run Model
        ↓
Estimate Heart Rate
        ↓
Visualize Results
```

---

# 🔄 Complete Workflow

```mermaid
sequenceDiagram

participant U as User
participant S as Smartphone
participant P as Processing Pipeline
participant M as ML Model
participant D as Dashboard

U->>S: Record fingertip video
S->>P: Provide video
P->>P: Extract frames
P->>P: Extract ROI
P->>P: Generate PPG signal
P->>P: Preprocess signal
P->>M: Provide model-ready features
M->>M: CNN + Self-Attention
M->>D: Predicted BPM
D->>U: Display heart-rate result
```

---

# 🧪 Experimental Comparison

The project evaluates two different approaches:

| Approach         | Method               | Purpose                                          |
| ---------------- | -------------------- | ------------------------------------------------ |
| 🧠 Deep Learning | CNN + Self-Attention | Learn temporal physiological patterns            |
| 📐 Classical     | PCA + FFT            | Provide interpretable signal-processing baseline |

This comparison helps analyze the trade-offs between **learned representations** and **traditional signal-processing techniques**.

---

# 🛠️ Engineering Highlights

## Machine Learning Engineering

* Designed a physiological signal preprocessing pipeline.
* Generated model-ready features from smartphone video.
* Developed a CNN-based temporal learning architecture.
* Integrated Self-Attention for temporal dependency modeling.
* Implemented model evaluation and benchmarking.

## Computer Vision

* Processed smartphone video frames using OpenCV.
* Extracted relevant fingertip regions.
* Converted spatial pixel information into temporal physiological signals.
* Considered motion artifacts during signal generation.

## Signal Processing

* Implemented detrending and normalization.
* Applied moving-average filtering.
* Implemented PCA-based signal extraction.
* Applied Butterworth bandpass filtering.
* Used FFT for frequency-domain heart-rate estimation.

## Software Engineering

* Developed a modular processing pipeline.
* Separated preprocessing, modeling, inference and visualization components.
* Built an interactive Streamlit application.
* Implemented automated prediction and result generation.
* Designed the workflow for reproducible experimentation.

---

# 📌 Key Technical Contributions

### 1. Smartphone-Based Physiological Monitoring

Developed a low-cost approach for estimating heart rate using **smartphone camera video**, reducing dependence on dedicated wearable sensors.

### 2. Hybrid Estimation Framework

Implemented both:

```text
Deep Learning
      +
Classical Signal Processing
```

to provide comparative evaluation.

### 3. Motion-Aware Learning

Integrated motion information with physiological signal features to improve the model's ability to distinguish meaningful physiological patterns from motion-related variations.

### 4. Attention-Based Temporal Modeling

Introduced Self-Attention into the CNN pipeline to capture important temporal relationships within the extracted PPG signal.

### 5. End-to-End Application

Combined:

```text
Video Acquisition
       ↓
Computer Vision
       ↓
Signal Processing
       ↓
Deep Learning
       ↓
Evaluation
       ↓
Interactive Dashboard
```

into a single end-to-end system.

---

# 📈 Results & Analysis

The system supports detailed analysis through:

* Actual vs Predicted BPM plots
* MAE comparison
* RMSE comparison
* Percentage error analysis
* Prediction correlation
* Classical vs Deep Learning comparison
* Signal visualization
* Prediction history

> Add your actual numerical results here once the final experiments are completed.

Example:

```text
Deep Learning Model
MAE  : XX BPM
RMSE : XX BPM

Classical rPPG
MAE  : XX BPM
RMSE : XX BPM
```

---

# ⚠️ Limitations

The current system may be affected by:

* Significant finger movement
* Poor lighting conditions
* Incorrect finger placement
* Camera quality
* Video compression
* Limited dataset size
* Subject variability
* Smartphone hardware differences

The current dataset contains **51 labeled recordings**, so larger and more diverse datasets would be required for stronger generalization.

---

# 🔮 Future Enhancements

### 📱 Mobile Deployment

Deploy the model directly as an Android/iOS application for on-device inference.

### 🎥 Real-Time Webcam / Camera Monitoring

Enable continuous heart-rate estimation using live smartphone or webcam streams.

### 👥 Multi-Person Estimation

Extend the system to detect and estimate heart rate for multiple subjects simultaneously.

### 🧠 Transformer-Based Architecture

Explore Transformer-based temporal architectures for improved physiological signal representation.

### 📊 Larger Dataset

Train and evaluate on larger, subject-independent datasets to improve generalization.

### ❤️ Multi-Vital Estimation

Extend the framework toward additional physiological parameters such as:

* Respiration Rate
* SpO₂
* HRV-related metrics

---

# 🏆 Project Outcomes

The project successfully demonstrates the feasibility of using **smartphone camera video and PPG-based signal analysis for heart-rate estimation**.

Key outcomes include:

* ✅ Smartphone-based video acquisition pipeline
* ✅ Physiological signal extraction
* ✅ Signal preprocessing and noise reduction
* ✅ CNN + Self-Attention Deep Learning model
* ✅ Classical PCA + FFT baseline
* ✅ Comparative model evaluation
* ✅ Interactive Streamlit dashboard
* ✅ Automated visualization and reporting
* ✅ End-to-end inference workflow

---

# 💼 Resume-Ready Project Description

### Smartphone-Based Heart Rate Estimation Using PPG

> Developed an AI-powered physiological monitoring system that estimates heart rate from smartphone-recorded fingertip videos using PPG principles. Implemented an end-to-end pipeline involving video preprocessing, ROI extraction, signal filtering, motion-aware feature generation, CNN-based temporal modeling with Self-Attention, and a classical PCA-FFT baseline. Built an interactive Streamlit dashboard for inference, visualization, performance evaluation, and result analysis.

### Technologies

**Python · PyTorch · OpenCV · NumPy · SciPy · Scikit-Learn · Pandas · Streamlit · Matplotlib · Signal Processing · Deep Learning · Computer Vision**

---

# 👨‍💻 Skills Demonstrated

```text
Python
│
├── Computer Vision
│   └── OpenCV
│
├── Signal Processing
│   ├── PPG
│   ├── PCA
│   ├── Filtering
│   └── FFT
│
├── Machine Learning
│   └── Scikit-Learn
│
├── Deep Learning
│   ├── PyTorch
│   ├── CNN
│   └── Self-Attention
│
├── Data Processing
│   ├── NumPy
│   └── Pandas
│
└── Application Development
    └── Streamlit
```

---

# ⚖️ Disclaimer

> **This project is intended strictly for educational and research purposes. It is not a certified medical device and should not be used for clinical diagnosis, treatment decisions, or emergency medical monitoring.**

---

# 🌟 Acknowledgement

This project demonstrates the application of **Computer Vision, Photoplethysmography (PPG), Digital Signal Processing, Machine Learning, and Deep Learning** to smartphone-based physiological monitoring.

---

## 📜 License

This project is intended for educational and research purposes.

---

## ⭐ If you found this project interesting

Consider giving the repository a ⭐ and exploring the implementation.

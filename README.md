# Video-Based Heart Rate Estimation using Remote Photoplethysmography (rPPG)

## Overview

Developed an AI-powered healthcare analytics system that estimates human heart rate from ordinary video recordings using Remote Photoplethysmography (rPPG). The system extracts subtle physiological signals from video frames and predicts heart rate using both Deep Learning and Classical Signal Processing techniques.

The project provides an end-to-end pipeline covering video preprocessing, physiological signal extraction, model training, performance evaluation, and real-time inference through an interactive Streamlit dashboard.

---

## Key Features

* Video-based heart rate estimation without wearable sensors
* Deep Learning pipeline using CNN + Self-Attention architecture
* Classical rPPG baseline using PCA and FFT analysis
* Automated signal extraction and preprocessing
* Video quality assessment module
* Interactive Streamlit dashboard for real-time prediction
* Model performance visualization and evaluation reports
* Downloadable prediction results and analysis reports

---

## Problem Statement

Traditional heart-rate monitoring requires dedicated hardware such as smartwatches, ECG devices, or pulse sensors.

This project explores a low-cost and contactless alternative by estimating heart rate directly from video recordings through Remote Photoplethysmography (rPPG), making physiological monitoring more accessible and scalable.

---

## System Architecture

```text
Input Video
      │
      ▼
Video Quality Analysis
      │
      ▼
ROI Extraction
      │
      ▼
Signal Generation
 ├── Green Channel Signal
 └── Motion Signal
      │
      ▼
Preprocessing & Normalization
      │
      ▼
─────────────────────────────────
│                               │
▼                               ▼
Deep Learning Pipeline      Classical Pipeline
CNN + Self Attention        PCA + FFT
│                               │
▼                               ▼
Predicted BPM             Predicted BPM
─────────────────────────────────
      │
      ▼
Performance Evaluation
      │
      ▼
Streamlit Dashboard
```

---

## Tech Stack

### Programming Languages

* Python

### Machine Learning & Deep Learning

* PyTorch
* NumPy
* Scikit-Learn
* SciPy

### Computer Vision

* OpenCV

### Data Processing

* Pandas
* OpenPyXL

### Visualization & Dashboard

* Streamlit
* Matplotlib

---

## Deep Learning Model

The proposed model combines Convolutional Neural Networks (CNNs) with a Self-Attention mechanism for physiological signal learning.

### Input Features

1. Green-channel intensity signal
2. Motion-based signal

### Architecture

```text
Input [2 × 600]

→ Conv1D (32 Filters)
→ ReLU

→ Conv1D (64 Filters)
→ ReLU

→ Conv1D (128 Filters)
→ ReLU

→ Self-Attention Layer

→ Adaptive Average Pooling

→ Fully Connected Layer

→ Heart Rate Prediction (BPM)
```

The self-attention layer helps the model capture temporal dependencies and identify meaningful physiological patterns across video frames.

---

## Classical Signal Processing Baseline

To benchmark model performance, a traditional rPPG pipeline was also implemented.

### Pipeline

* RGB Signal Extraction
* Detrending
* Signal Normalization
* Moving Average Filtering
* Principal Component Analysis (PCA)
* Butterworth Bandpass Filtering
* Fast Fourier Transform (FFT)
* Dominant Frequency Detection
* BPM Estimation

This provides an interpretable baseline for comparison against the deep learning approach.

---

## Dataset

* 51 labeled video recordings
* Ground truth heart-rate values stored in Excel
* Each video mapped to its corresponding BPM label
* Standardized preprocessing pipeline for reproducibility

---

## Dashboard Capabilities

The Streamlit application provides:

### Overview Analytics

* MAE comparison
* RMSE comparison
* Accuracy visualization

### Video Analysis

* Upload MP4, AVI, MOV files
* Real-time heart-rate prediction
* Signal visualization
* CSV export

### Model Evaluation

* Prediction vs Actual plots
* Error analysis
* Performance metrics

### Historical Tracking

* Prediction history
* Downloadable reports

---

## Performance Metrics

The system evaluates model performance using:

* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)
* Percentage Error
* Prediction vs Actual Correlation Analysis

---

## Engineering Highlights

### Machine Learning Engineering

* Signal preprocessing pipeline
* Feature engineering from physiological signals
* Deep learning model development
* Model evaluation and benchmarking

### Software Engineering

* Modular architecture
* Reproducible training workflow
* Interactive dashboard development
* Automated data processing pipeline

### Research Contributions

* Comparative analysis of Deep Learning vs Classical rPPG methods
* Integration of motion-aware physiological signal extraction
* Attention-based temporal modeling for heart-rate estimation

---

## Project Outcomes

* Successfully developed a contactless heart-rate estimation system
* Implemented and compared Deep Learning and Signal Processing approaches
* Built an end-to-end deployable inference dashboard
* Demonstrated the feasibility of low-cost physiological monitoring using video analytics

---

## Future Enhancements

* Real-time webcam-based monitoring
* Multi-person heart-rate estimation
* Mobile application deployment
* Larger subject-independent datasets
* Transformer-based temporal architectures
* Additional vital sign estimation (Respiration Rate, SpO₂)

---

## Disclaimer

This project is intended for educational and research purposes only and is not a certified medical device. Predictions should not be used for clinical diagnosis or emergency decision-making.

# Video-Based Heart-Rate Estimation with Remote PPG

An end-to-end research prototype for estimating heart rate from ordinary video. The project combines remote photoplethysmography (rPPG) signal extraction with two estimators:

1. A learned 1D CNN with self-attention.
2. A classical PCA plus FFT signal-processing baseline.

The project includes a reproducible training and evaluation notebook, a Streamlit dashboard for local inference, precomputed evaluation tables, and the trained PyTorch checkpoint.

> **Research disclaimer:** This software is not a medical device. Video-based estimates can be affected by lighting, motion, camera position, skin appearance, compression, and capture quality. Do not use the output for diagnosis, treatment, or emergency decisions.

## Project Contents

All runnable project files are in [`final_project/`](final_project/).

```text
final_project/
├── app.py                              # Streamlit dashboard and inference service
├── final_model_prediction.ipynb        # Training, evaluation, signal walkthrough
├── ProjectDatasetReadings.xlsx         # Ground-truth heart-rate labels
├── DatasetVideoFiles/                   # Input videos, one label per video
├── hr_model_self_attention_best.pth    # PyTorch model state dictionary
├── evaluation_results.csv              # Deep-model predictions and errors
├── classical_rppg_results.csv          # Classical baseline predictions and errors
├── requirements.txt                    # Python dependencies
└── README.md                           # Folder-level project guide
```

## High-Level Design

```text
Video file
	|
	+--> Quality inspection ------------------------------+
	|                                                     |
	+--> Deep pipeline: ROI -> green signal + motion      |
	|                    -> pad/standardize              |
	|                    -> CNN -> self-attention         |--> BPM estimate
	|                                                     |
	+--> Classical pipeline: RGB -> detrend -> normalize |
								-> smooth -> PCA -> bandpass     |
								-> FFT peak selection -----------+
```

The training notebook and dashboard share the same deep-model architecture and the same two-channel deep input: a normalized green-channel trace and a normalized frame-to-frame motion trace. The dashboard also provides a robust center-ROI fallback for videos whose dimensions do not match the bundled dataset.

## Complete Workflow

### 1. Prepare the dataset

The dataset consists of recorded videos and an Excel label file. Each video is matched to a heart-rate label through its filename stem:

```text
Video: DatasetVideoFiles/1.mp4
Label key: 1
Label column: Heart Rate (bpm)
```

The notebook expects `ProjectDatasetReadings.xlsx` and `DatasetVideoFiles/` beside the notebook. The included dataset contains 51 videos. The label loader reads `FileName` and `Heart Rate (bpm)` from the workbook.

### 2. Read video frames and define the region of interest

For each video, OpenCV reads at most 600 frames. The training data uses the fixed ROI `frame[100:200, 150:250]`, which matches the bundled 640x352 videos. This region is summarized frame by frame instead of passing complete images to the model.

For dashboard inference, the same ROI is used when possible. Smaller or differently sized videos use a safely clipped center ROI. This fallback improves robustness but does not eliminate domain shift from a different camera, subject position, or capture protocol.

### 3. Extract deep-learning features

Two one-dimensional signals are calculated for every frame:

- **Green signal:** the mean green-channel intensity inside the ROI. Changes in skin or fingertip color caused by blood-volume variation are the rPPG-related component.
- **Motion signal:** the mean absolute pixel difference between the current ROI and the previous ROI. This gives the model an explicit indicator of movement and motion-related noise.

Videos shorter than 600 readable frames are padded by repeating the last value. Longer videos are truncated to 600 frames. Each channel is standardized independently using:

```text
standardized_signal = (signal - mean(signal)) / (std(signal) + 1e-8)
```

The final tensor has shape `[2, 600]`, and a batch passed to PyTorch has shape `[batch, 2, 600]`.

### 4. Train the CNN plus self-attention estimator

The learned estimator is a regression model:

```text
[2, 600]
	-> Conv1d(2, 32, kernel=5) + ReLU
	-> Conv1d(32, 64, kernel=3) + ReLU
	-> Conv1d(64, 128, kernel=3) + ReLU
	-> self-attention over the 600 time positions
	-> adaptive average pooling over time
	-> Linear(128, 1)
	-> predicted BPM
```

The self-attention block learns query, key, and value projections with 1x1 convolutions. It computes scaled dot-product attention across time, allowing the model to relate signal patterns at different frame positions. Adaptive average pooling converts the temporal feature sequence into one fixed-size representation before the final BPM regression layer.

Training uses:

- Adam optimizer
- Learning rate `0.001`
- Huber loss
- Batch size `4`
- A deterministic PyTorch seed of `42`
- An 80/20 random training/validation split
- CUDA when available, otherwise CPU

The notebook defaults to 20 epochs for a quick run. The original full configuration is 200 epochs and can take about an hour on a single CPU core for this small dataset. The trained weights are saved to `hr_model_self_attention_best.pth`.

### 5. Evaluate the learned estimator

The notebook runs inference over the dataset and writes `evaluation_results.csv` with:

| Column | Meaning |
| --- | --- |
| `Video` | Input video filename |
| `Predicted_BPM` | Model prediction |
| `Actual_BPM` | Workbook label |
| `Absolute_Error_BPM` | Absolute prediction error |

It also reports mean absolute error (MAE), root mean squared error (RMSE), and average percentage error. The notebook creates a predicted-versus-actual scatter plot with an ideal diagonal reference line.

**Evaluation interpretation:** The training/validation split is used during training, but the notebook's final `evaluate_all_videos` call evaluates every video in the dataset, including videos used for training. Therefore, `evaluation_results.csv` is a project evaluation artifact, not an unbiased held-out test report. A production-quality study should reserve a subject-independent test set or use cross-validation.

### 6. Run the classical rPPG baseline

The classical path provides an interpretable reference without neural-network weights:

1. Read up to 600 frames and resize each frame to 100x100.
2. Convert BGR frames to RGB and calculate mean red, green, and blue intensity per frame.
3. Detrend each color channel to reduce slow illumination changes.
4. Normalize each channel safely.
5. Apply a three-sample moving-average filter.
6. Apply PCA to the RGB matrix and select the first principal component as the pulse signal.
7. Apply a fourth-order Butterworth band-pass filter from 0.4 to 4.0 Hz.
8. Compute the real FFT and select the strongest frequency from 40 to 180 BPM.
9. Convert the dominant frequency to BPM.

The results are written to `classical_rppg_results.csv` using the same schema as the deep-model results. This baseline is useful for comparison because it exposes each signal-processing stage and does not require model training.

### 7. Inspect video quality

Before prediction, the dashboard reads up to 600 frames and calculates:

- Frame rate and duration
- Average grayscale brightness
- Average frame-to-frame motion
- Number of readable frames

Quality is classified as:

- **Low:** fewer than 100 frames, brightness outside 30-230, or motion above 20
- **Medium:** motion above 10 but not otherwise low quality
- **Good:** all other cases

Quality is a warning signal, not a clinical confidence score. A low-quality video may still produce a numerical result, but the result should be treated as inconclusive.

### 8. Use the Streamlit dashboard

The dashboard, implemented in [`final_project/app.py`](final_project/app.py), has four views:

- **Overview:** compares deep and classical results using MAE, RMSE, and percentage within +/-5 BPM.
- **Analyze video:** accepts MP4, AVI, or MOV input, runs quality checks, executes one or both estimators, plots the green trace, and allows CSV download.
- **Model performance:** displays predicted-versus-actual scatter plots, error bars, threshold filtering, and downloadable evaluation data.
- **Data & history:** reports bundled sample/checkpoint availability and displays locally saved inference history.

The dashboard caches the loaded model and result tables. Uploaded videos are written to a temporary file for OpenCV processing and deleted after analysis. Saved local history is appended to `prediction_history.csv`.

## Installation

Use Python 3.10 or newer in a virtual environment.

```powershell
cd final_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The dependencies cover Streamlit, PyTorch, OpenCV, NumPy, pandas, SciPy, scikit-learn, and Excel support through openpyxl.

## Run the Dashboard

From `final_project/`:

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit, then select **Analyze video** and upload a recording. For the most reliable prototype results, use a steady camera, even lighting, a visible ROI, and at least 20 seconds of video.

## Run the Notebook

1. Install the dependencies above.
2. Open `final_model_prediction.ipynb` in Jupyter or VS Code.
3. Confirm that the notebook working directory is `final_project/`.
4. Run the cells from top to bottom.
5. Start with `EPOCHS = 5` or `20` to validate the environment.
6. Increase to `200` or use a CUDA-enabled device for a longer training run.

The notebook generates or refreshes `evaluation_results.csv`, `classical_rppg_results.csv`, and `hr_model_self_attention_best.pth`. Because the notebook is a research workflow rather than a packaged training script, changing paths, ROI coordinates, frame limits, or split logic should be documented with the resulting experiment.

## Reproducibility and Limitations

- The bundled deep checkpoint is a state dictionary; the architecture in `app.py` must match the architecture used during training.
- Training uses a random 80/20 split. The seed is fixed, but the split is not subject-independent.
- The fixed ROI is tailored to the bundled video dimensions and framing.
- The model input is limited to 600 frames, so longer recordings are truncated.
- FFT resolution depends on video duration and frame rate; short or variable-rate videos can produce coarse estimates.
- Lighting changes, camera motion, subject motion, occlusion, compression, and skin-region selection can distort the rPPG signal.
- The result files contain estimates and errors, not calibrated clinical measurements.

## Output Artifacts

| Artifact | Produced by | Purpose |
| --- | --- | --- |
| `hr_model_self_attention_best.pth` | Notebook | Saved deep-model weights |
| `evaluation_results.csv` | Notebook | Deep-model predictions and errors |
| `classical_rppg_results.csv` | Notebook | Classical baseline predictions and errors |
| `prediction_history.csv` | Dashboard | Optional local inference history |
| `heart_rate_analysis.csv` | Dashboard download | One uploaded-video analysis |

## Citation and Attribution

This repository is an educational and research implementation of video-based rPPG heart-rate estimation. When using it in a report or experiment, document the video capture conditions, preprocessing settings, train/validation split, checkpoint, and evaluation protocol so results can be interpreted and reproduced.
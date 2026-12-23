# Heart Rate Estimation from Video

This folder is the runnable project described in the repository-level [README](../README.md). It contains the complete rPPG notebook, the Streamlit application, the 51 bundled videos, labels, trained checkpoint, and evaluation artifacts.

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and authorize access to this repository.
2. Choose **Create app**, select this repository and the `main` branch.
3. Set **Main file path** to `final_project/app.py`, then deploy.

The app's dependencies are defined in `final_project/requirements.txt`. The deployed app uses CPU inference; uploaded videos and saved history are processed on the app instance and should not be treated as durable storage.

For model training and the full signal-processing walkthrough, open `final_model_prediction.ipynb` and run its cells from top to bottom. Begin with a small epoch count such as 5 or 20 before attempting the 200-epoch configuration.

## Main Components

- `app.py`: Streamlit inference dashboard with deep and classical estimators.
- `final_model_prediction.ipynb`: dataset loading, ROI feature extraction, CNN/self-attention training, evaluation, classical rPPG baseline, and visual walkthrough.
- `DatasetVideoFiles/`: 51 MP4 recordings.
- `ProjectDatasetReadings.xlsx`: filename-to-heart-rate labels.
- `hr_model_self_attention_best.pth`: saved PyTorch state dictionary.
- `evaluation_results.csv`: deep estimator output.
- `classical_rppg_results.csv`: PCA/FFT baseline output.

## Important Evaluation Note

The notebook creates an 80/20 training/validation split, then its final evaluation function runs across all videos. The checked-in evaluation CSV should therefore be treated as a project reference artifact, not as a strictly held-out test result. For a formal study, use a subject-independent test set or cross-validation.

This is a research prototype and not a medical device. Do not use its output for diagnosis or treatment decisions.

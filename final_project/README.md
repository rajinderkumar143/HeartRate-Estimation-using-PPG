# Heart Rate Estimation from Video (rPPG) — Ready-to-run project

## What's in this folder
- `final_model_prediction.ipynb` — the fixed, runnable notebook
- `DatasetVideoFiles/` — the 51 videos from your zip (1.mp4 ... 51.mp4)
- `ProjectDatasetReadings.xlsx` — the heart-rate labels (FileName, Age, Gender, Heart Rate)

## Why the original notebook couldn't run
The original notebook's first two cells trained on a separate dataset (`PPG-BP dataset.xlsx`,
sheet `"cardiovascular dataset"`, plus a folder of `.txt` PPG signal files) that was never
part of your upload. Those cells have been removed. The rest of the notebook — the part that
trains directly on your video files — has been fixed and kept, since it matches your data exactly
(all 51 videos have a matching label, verified).

## How to run
1. Install dependencies:
   ```
   pip install torch opencv-python pandas numpy scikit-learn scipy matplotlib openpyxl
   ```
2. Keep the folder structure as-is (notebook, `DatasetVideoFiles/`, and the `.xlsx` all side by side).
3. Open `final_model_prediction.ipynb` in Jupyter and run all cells top to bottom.

## Streamlit dashboard

The responsive dashboard exposes the trained CNN + self-attention model, classical PCA/FFT
baseline, quality checks, performance charts, downloadable results, and local inference history.

1. Install the dashboard dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Start the application from this directory:
   ```
   streamlit run app.py
   ```
3. Open the local URL shown in the terminal. Upload an MP4/AVI video and select the estimator.

This is an rPPG research prototype, not a medical device. Do not use its output for diagnosis or
treatment decisions.

## Note on runtime
Training for the full 200 epochs (the original "best accuracy" setting) takes roughly an hour on a
single CPU core (~20-25s/epoch for this 51-video dataset). Set `EPOCHS = 20` first to confirm
everything runs end-to-end in a few minutes, then set it back to 200 (or run on a GPU) for the real result.

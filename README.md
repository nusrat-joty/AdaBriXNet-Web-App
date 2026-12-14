# AdaBriXNet Web App

A Streamlit web application for your notebook's AdaBriXNet binary brain CT classifier.

## 1. Put these files in one folder

- `app.py`
- `requirements.txt`
- `AdaBriXNet_base.weights.h5`
- `AdaBriXNet_adapted.weights.h5` (optional, but recommended)

Rename the uploaded weight files:
- `AdaBriXNet_base.weights(1).h5` -> `AdaBriXNet_base.weights.h5`
- `AdaBriXNet_adapted.weights(1).h5` -> `AdaBriXNet_adapted.weights.h5`

The app loads adapted weights if present; otherwise it loads base weights.

## 2. Install

Use Python 3.10 or 3.11 in a virtual environment.

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

## 3. Run locally

```bash
streamlit run app.py
```

Streamlit will print a local URL, usually http://localhost:8501.

## 4. Deploy

For Streamlit Community Cloud:
1. Create a GitHub repository.
2. Add `app.py` and `requirements.txt`.
3. Add the weight files if your repository/private deployment policy permits it.
4. In Streamlit Community Cloud, create an app from that repository and select `app.py`.

If the weight files are too large for GitHub, store them in an approved model/file hosting location and download them during deployment, or use a server/container host with persistent storage. Do not commit private or sensitive patient images.

## 5. How the threshold works

The app uses confidence = max(P(Normal), P(Stroke)).
Default threshold is 0.80:
- confidence >= 0.80: display the predicted class.
- confidence < 0.80: ask for a verified Normal/Stroke label, fine-tune, and predict again.

Change `CONFIDENCE_THRESHOLD` near the top of `app.py` if needed. This is not the same as the notebook's `conf_margin=0.30`, although 0.80 corresponds to its 0.20/0.80 probability boundary.

## 6. Adaptive-learning notes

- The verified label is used for fine-tuning.
- BatchNormalization layers are frozen.
- Learning rate is 1e-5, with augmentation and a replay buffer.
- Updated weights are saved to `AdaBriXNet_adapted.weights.h5`.
- Labeled feedback examples are saved in `feedback_replay.npz`.

Important difference from the notebook: the notebook replay buffer samples from the original training generator. A deployed app does not have that generator unless you also provide the original training dataset. This app therefore replays previously labeled feedback images only. That is weaker protection against catastrophic forgetting. For a robust deployment, provide a curated, consented representative replay dataset and evaluate on a fixed validation set before promoting new weights.

## 7. Medical safety

This is a research/educational demonstration, not a clinically validated diagnostic system. A confidence threshold does not establish correctness. Labels used for adaptation must come from a qualified reviewer. Do not use predictions for patient care.

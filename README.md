# SignSpeak

**Real-time ASL hand gesture recognition using computer vision and classical machine learning.**

SignSpeak classifies 28 trained hand gesture labels using MediaPipe landmarks, geometric feature engineering and a custom-trained Random Forest. FastAPI serves predictions to a React and TypeScript webcam workspace.

[Live website](https://signspeak-realtime.vercel.app/) · [Recognition workspace](https://signspeak-realtime.vercel.app/app) · [Getting started](#getting-started) · [Model and evaluation](#model-and-evaluation)

> **Live demo:** The frontend is deployed on Vercel. Webcam recognition currently requires the FastAPI backend to be running locally or at a reachable hosted endpoint. Follow the [local setup](#getting-started) to try the complete system.

| 28 classes | 4,093 samples | 21 landmarks | 35 features | 400 trees |
| :---: | :---: | :---: | :---: | :---: |
| A–Z + 2 signs | Geometric dataset | Per detected hand | Angles + distances | Random Forest |

## Interface Previews

| Landing Page — Dark | Recognition Workspace — Dark |
|---|---|
| ![Landing Dark](docs/screenshots/landing-dark.png) | ![Dashboard Dark](docs/screenshots/dashboard-dark.png) |

| Landing Page — Light | Recognition Workspace — Light |
|---|---|
| ![Landing Light](docs/screenshots/landing-light.png) | ![Dashboard Light](docs/screenshots/dashboard-light.png) |
## Overview

Rather than classifying raw pixels directly, SignSpeak separates landmark detection from gesture classification. It uses joint angles and normalized distances to create a compact, inspectable representation of hand geometry.

**Scope:** Single-hand, frame-by-frame classification of isolated gesture labels — not continuous ASL translation.

## Features

- **Webcam recognition:** Explicit camera opt-in, mirrored preview, start/stop, gesture confidence and session history.
- **Gesture library:** All 28 class labels with interactive hand landmark diagrams.
- **Text output:** Accumulate detected labels, insert spaces, backspace, copy and clear.
- **Inference controls:** Backend health checks, automatic pause on disconnection, adjustable capture intervals (200–2000 ms) and non-overlapping prediction requests.
- **Accessible interface:** Responsive dark/light themes, keyboard navigation and reduced-motion support.
- **ML workflow:** Included dataset, training scripts, pre-trained model and pinned inference dependencies.

## How it works

```text
Browser webcam
      │  JPEG frame (only during active recognition)
      ▼
FastAPI · POST /predict
      │
      ▼
MediaPipe Hands
      │  21 landmarks × (x, y, z)
      ▼
Geometric feature extraction
      ├─ 15 inter-joint angles
      └─ 20 normalized wrist-to-landmark distances
      │  35 numerical features
      ▼
Random Forest classifier · 400 trees
      │
      ▼
Predicted gesture + model confidence
      │
      ▼
Recognition workspace · text output · detection history
```

The feature extractor computes 15 joint angles and 20 normalized Euclidean distances from the wrist (landmark 0). For session history, the frontend uses at least two consecutive matching predictions above 50% confidence to reduce transient detections.

## Model and evaluation

| Specification | Value |
| --- | --- |
| Supported class labels | A–Z, THANK YOU, I LOVE YOU |
| Number of classes | 28 |
| Dataset | 4,093 labeled geometric feature samples |
| Input features | 35 (15 angles + 20 normalized distances) |
| Algorithm | scikit-learn Random Forest classifier |
| Number of estimators | 400 |
| Maximum tree depth | 18 |
| Minimum samples per leaf | 2 |
| Class weighting | `balanced` |
| Evaluation split | 80:20 stratified train/test split |
| Random seed | 42 |
| Serialized model | [gesture_model.pkl](backend/gesture_model.pkl) (Joblib, scikit-learn 1.7.2) |
| Feature dataset | [gestures.csv](backend/data/gestures.csv) |

### Evaluation result: 99.88% holdout accuracy

The training script reported **99.88% test accuracy** on an 80:20 stratified split of the custom dataset.

This controlled result is not an independently validated cross-user or real-world benchmark. Live webcam testing revealed confusion between similar gestures and variable confidence. The displayed confidence is a classifier-estimated probability, not a guarantee of correctness.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Computer vision | MediaPipe Hands, OpenCV |
| Feature engineering and ML | Python, NumPy, Pandas, SciPy, scikit-learn, Joblib |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | React 18, TypeScript, Vite 5, Tailwind CSS, Lucide |
| Testing | Vitest, Testing Library |
| Frontend deployment | Vercel |

## Getting started

### Prerequisites

- Git
- Node.js and npm (Node.js 24.x is used by the production deployment)
- Python 3.10 (Python 3.10.11 is the verified local inference environment)
- A webcam and a browser with camera support

The model is already included. No model training is required to run the application.

### 1. Clone the repository

```bash
git clone https://github.com/hellykhadka7/sign-speak-ai.git
cd sign-speak-ai
```

### 2. Start the backend

Open a terminal in the repository root.

**Windows (PowerShell)**

```powershell
cd backend
py -3.10 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

**macOS / Linux**

```bash
cd backend
python3.10 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

The runtime was verified on Windows with Python 3.10.11; package availability may vary on other platforms.

Confirm that [http://localhost:8000/health](http://localhost:8000/health) returns:

```json
{"status": "healthy"}
```

Keep the backend terminal running.

> The server binds to the local machine only. Use the [pinned requirements](backend/requirements.txt): avoid installing both OpenCV variants or upgrading scikit-learn independently of the serialized model.

### 3. Start the frontend

Open a **second terminal** in the repository root.

```bash
cd frontend
npm ci
npm run dev
```

Open the URL printed by Vite and navigate to `/app`. Once the backend is connected:

1. Click **Enable Camera** and grant webcam permission.
2. Click **Start Recognition** and present a supported hand gesture.
3. View predictions, confidence and detected text. Stop recognition when finished.

### Backend configuration

The default backend address is `http://localhost:8000`. To use a different endpoint, copy [`frontend/.env.example`](frontend/.env.example) to `frontend/.env` and configure:

```dotenv
VITE_BACKEND_URL=http://localhost:8000
```

The backend URL can also be changed at runtime under **Advanced Settings → Backend URL** in the workspace.

Use a reachable HTTPS backend for public inference. Rebuild after changing the Vite environment variable. A public frontend connecting to localhost may require local network access permission.

## API reference

Local base URL: `http://localhost:8000`

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/health` | Backend availability check |
| POST | `/predict` | Classify a base64-encoded webcam frame |

**Prediction request**

```json
{
  "image": "<base64-encoded-jpeg>"
}
```

**Example response — hand detected**

```json
{
  "gesture": "I LOVE YOU",
  "confidence": 0.96
}
```

**Response — no hand detected**

```json
{
  "gesture": "None",
  "confidence": 0.0
}
```

Confidence ranges from 0 to 1. The hand-detected example is illustrative.

## Repository structure

```text
sign-speak-ai/
├── frontend/                     # React, TypeScript and Vite application
│   ├── src/
│   │   ├── components/           # Interface components
│   │   ├── data/                 # Gesture reference and landmark catalog
│   │   ├── hooks/                # Webcam and recognition lifecycle
│   │   ├── pages/                # Landing, recognition workspace, not found
│   │   ├── styles/               # Shared design styles
│   │   ├── test/                 # Automated frontend tests
│   │   └── theme/                # Dark/light theme support
│   ├── .env.example
│   ├── package.json
│   ├── package-lock.json
│   └── vercel.json
├── backend/
│   ├── data/
│   │   ├── gestures.csv          # Labeled geometric features
│   │   └── check_csv.py          # Dataset verification
│   ├── main.py                   # FastAPI inference service
│   ├── gesture_model.pkl         # Pre-trained Random Forest
│   ├── collect_data.py           # Dataset collection
│   ├── train_model.py            # Training and evaluation
│   ├── realtime_predict.py       # Standalone OpenCV recognition
│   ├── requirements.txt          # Inference dependencies
│   └── requirements-training.txt # Training dependencies
├── docs/screenshots/
├── .gitignore
├── vercel.json
└── README.md
```

### Training and development

The collection, training and standalone prediction scripts are included under `backend/`. Review [the training dependencies](backend/requirements-training.txt) and preserve the existing model before retraining.

To run frontend checks, use the following commands from `frontend/` after installing dependencies:

```bash
npx tsc --noEmit
npm run lint
npm run test
npm run build
```

Use `npm run preview` to serve the production build locally.

## Privacy and limitations

- **Camera privacy:** Frames are sent to the configured backend only during active recognition, not while the local preview is paused.
- **Static classification:** One hand is processed per frame. J, Z and THANK YOU are trained labels, but their motion trajectories are not modeled.
- **Generalization:** Results vary with hand orientation, lighting, background, camera distance and similarity between poses.
- **Language scope:** Text output accumulates labels; it does not interpret ASL grammar, facial expressions, body language or continuous signed sentences.

## Potential improvements

- More diverse training data and evaluation on unseen users and sessions.
- Better discrimination of similar poses and confidence calibration.
- Temporal gesture recognition and multi-hand support.
- A publicly accessible inference backend.

## Author and acknowledgements

**Gaurab Khadka** · [GitHub](https://github.com/hellykhadka7)

Built with open-source tools including [MediaPipe](https://github.com/google-ai-edge/mediapipe), [OpenCV](https://opencv.org/), [scikit-learn](https://scikit-learn.org/), [FastAPI](https://fastapi.tiangolo.com/) and [React](https://react.dev/).

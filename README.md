# PenCap AI — Real-Time Manufacturing Defect Detection

PenCap AI is a real-time computer-vision quality-inspection system that detects whether manufactured pens are **CAPPED** (`class_id: 1`) or **UNCAPPED** (`class_id: 0`). It pairs a high-throughput Python/FastAPI backend with a progressive web app (PWA) frontend and an active-learning retraining loop.

## Key Features

- **High-Throughput Inference Pipeline (38+ FPS Target)**:
  - Fast base64 decoding via OpenCV (`cv2.imdecode`) with Pillow fallback.
  - Pluggable `InferenceBackend` supporting **ONNX Runtime** (`ORT_ENABLE_ALL`, multi-threaded CPU/CUDA), **Ultralytics YOLO** (`.pt`), and a graceful mock fallback when weights are not yet placed.
  - Startup model warmup (`warmup()`) and thread-safe sliding-window FPS / P95 latency telemetry (`ThroughputTracker`).
- **Modular FastAPI REST API**:
  - Clean separation of concerns across `config.py`, `schemas.py`, `pipeline.py`, `storage.py`, `active_learning.py`, and `main.py` (application factory + dependency injection).
  - Strict Pydantic v2 request/response validation and structured HTTP error handling (`400` on malformed images, `422` on invalid schemas).
- **Active-Learning Retraining Loop**:
  - Flags uncertain predictions (`0.25 <= conf < 0.65`) and human-corrected labels from `/save`.
  - Automatically splits labeled samples into YOLO `train/` and `val/` sets, generates `dataset/data.yaml`, fine-tunes YOLO weights, exports optimized ONNX, and hot-reloads the live pipeline.
- **Linux Deployment & GitHub CI**:
  - Production Linux startup script (`backend/start.sh`), `backend/Dockerfile`, and `.github/workflows/ci.yml` running `pytest` and throughput benchmarks on `ubuntu-latest`.

## Project Structure

```text
.
├── .github/workflows/ci.yml      # Linux CI pipeline (pytest + benchmark)
├── .gitignore
├── README.md
├── backend/
│   ├── Dockerfile                # Linux Python 3.11 container
│   ├── active_learning.py        # Uncertainty sampling & YOLO retraining loop
│   ├── benchmark.py              # Pipeline FPS & latency benchmark CLI
│   ├── config.py                 # Environment-backed Settings dataclass
│   ├── main.py                   # FastAPI app factory & REST endpoints
│   ├── pipeline.py               # OpenCV/ONNX/YOLO inference & FPS tracker
│   ├── requirements.txt          # Python dependencies
│   ├── schemas.py                # Pydantic v2 request/response models
│   ├── start.bat                 # Windows startup script
│   ├── start.sh                  # Linux production startup script
│   ├── storage.py                # Dataset & JSONL annotation repository
│   └── tests/                    # Strict pytest unit & API test suite
│       ├── conftest.py
│       ├── test_api.py
│       ├── test_pipeline.py
│       └── test_storage_and_active_learning.py
└── frontend/                     # Real-time PWA inspection UI
    ├── app.js
    ├── index.html
    ├── manifest.json
    ├── style.css
    └── sw.js
```

## REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health, active inference backend (`onnxruntime` / `yolo_pt` / `mock`), and target FPS |
| `POST` | `/predict` | Accepts base64 image & `conf_threshold`; returns class, confidence, normalized & pixel bboxes, latency, FPS, and `uncertain` flag |
| `POST` | `/save` | Saves image + YOLO `.txt` label + JSONL metadata; queues human-corrected or low-confidence samples for active learning |
| `GET` | `/stats` | Returns total saved samples and `CAPPED` / `UNCAPPED` class distribution |
| `GET` | `/metrics` | Real-time throughput telemetry (`current_fps`, `peak_fps`, `avg_latency_ms`, `p95_latency_ms`, `target_met`) |
| `GET` | `/active-learning` | Active-learning queue size, readiness threshold, and retraining history |
| `POST` | `/retrain` | Prepares YOLO train/val splits (`data.yaml`), runs fine-tuning + ONNX export, and hot-reloads the model |

## Setup & Usage

### 1. Local Development (Windows)

#### Option A: Quick Start (`start.bat`)

```powershell
cd backend
.\start.bat
```

#### Option B: Virtual Environment (PowerShell)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

To serve the frontend locally from the project root in a second terminal:

```powershell
cd frontend
python -m http.server 3000
```

Then open `http://localhost:3000` in your browser (API runs on `http://localhost:8000`).

### 2. Local Development (Linux / macOS)

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./start.sh
```

> Place trained weights at `backend/runs/pen_cap/pen_cap_model/weights/best.pt` (or `best.onnx` for ONNX Runtime acceleration). Without weights, the API runs in mock mode so the frontend and endpoints remain testable.

### 3. Docker (Linux)

```bash
docker build -f backend/Dockerfile -t pencap-ai-backend .
docker run -p 8000:8000 pencap-ai-backend
```

### 4. Running Unit Tests & Throughput Benchmark

From the project root (Windows PowerShell or Linux/macOS):

```powershell
# Run full unit & API test suite
python -m pytest backend/tests -v

# Benchmark pipeline decoding + preprocessing + inference throughput
cd backend
python benchmark.py --frames 200
```

## Git / GitHub Workflow

1. Create feature branches from `main` (`git checkout -b feat/<name>`).
2. Run `pytest backend/tests -v` locally before pushing.
3. Open a Pull Request; `.github/workflows/ci.yml` automatically validates tests and pipeline throughput on Linux (`ubuntu-latest`).

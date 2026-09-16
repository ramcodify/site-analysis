# BuildSight AI: An Integrated Cyber-Physical Platform for Real-Time Worker Safety Analytics, Nine-Stage Progress Monitoring, and Quantile Schedule Delay Forecasting

**Official Implementation & Publication Repository**  
*Target Venues:* IEEE Transactions on Industrial Informatics / Automation in Construction (Elsevier)  

**Authors:**  
- **Vimaladevi M** — Associate Professor, Dept. of AI & DS, Kongu Engineering College, Perundurai, Tamil Nadu, India (`vimaladevi.ai@kongu.edu`)  
- **Ramvignesh G · Raagul V C · Sri Dharshnna P** — Dept. of AI & DS, Kongu Engineering College (`ramvigneshg.23aid@kongu.edu`, `raagulvc.23aid@kongu.edu`, `sridharshnnap.23aid@kongu.edu`)  

📄 **Full Research Paper Manuscript:** [`RESEARCH_PAPER_MANUSCRIPT.md`](RESEARCH_PAPER_MANUSCRIPT.md)  
🖼️ **Embedded Publication Figures:** [`paper_figures/`](paper_figures/)  

---

## 🚀 Quick Start

### Option 1 — PowerShell Launcher (Windows Recommended)
```powershell
.\run.ps1
```

### Option 2 — Bash Launcher (Linux / macOS)
```bash
./run.sh
```

### Option 3 — Manual Multi-Terminal Start
```bash
# Terminal 1 — Backend FastAPI Service
cd buildsight-ai/backend
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — Frontend React 18 + Vite Portal
cd buildsight-ai/frontend
npm run dev -- --host 0.0.0.0 --port 5173
```

| Service | Endpoint URL | Description |
|---|---|---|
| **Frontend Web Portal** | `http://localhost:5173` | React 18 + Vite Real-time Safety & Progress Dashboard |
| **Backend API Service** | `http://localhost:8000` | FastAPI Async Microservice (CPU / GPU Optimized) |
| **Swagger Interactive Docs** | `http://localhost:8000/docs` | OpenAPI 3.0 Real-Time Endpoint Documentation |
| **Research Paper Viewer** | `http://localhost:5173/reports` | In-app Live Markdown Manuscript Reader & Benchmark Cards |
| **MongoDB Feature Store** | `mongodb://localhost:27017` | Persistent Feature & Event Bus (`buildsight_ai`) |

---

## 🏛️ Tri-Module Cyber-Physical Architecture

BuildSight AI organizes construction site monitoring into three tightly coupled modules operating over an asynchronous event bus and MongoDB feature store:

```
[ CCTV / Drone Video Streams (1080p, 30 FPS) ]
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ MODULE 1: Worker Safety Analytics & Biometric Re-ID        │
│  • Fine-Tuned YOLO11-Nano (5 classes, 640×640 px)          │
│  • Spatial-Anatomical Containment (Head, Torso, Hand Zones) │
│  • High-Vis HSV Color Verification & Skin-Tone Gating       │
│  • ByteTrack Inter-Frame Association                        │
│  • OpenCV YuNet Face Detection + SFace 128D Cosine Re-ID   │
└────────────────────────────┬────────────────────────────────┘
                             │ Compliance Events & Active Worker Telemetry
                             ▼
┌─────────────────────────────────────────────────────────────┐
│ MODULE 2: Nine-Stage Monotonic Progress Analytics          │
│  • EfficientNet-B0 Compound Scaling Classifier             │
│  • 10-Pass Monte Carlo Dropout (p=0.3) Epistemic Uncertainty│
│  • Monotonic HMM Viterbi Temporal Sequence Decoder         │
│  • Percent-Complete Weighted Aggregator (100% Total)        │
│  • Real-Time Schedule Performance Index (SPI = Actual/Plan) │
└────────────────────────────┬────────────────────────────────┘
                             │ Live SPI, Velocity & Incident Telemetry
                             ▼
┌─────────────────────────────────────────────────────────────┐
│ MODULE 3: Quantile Schedule Delay Forecasting & GraphRAG   │
│  • Dual-Head Gradient Boosted Decision Trees (GBDT)        │
│  • Quantile Regression Bounds (P10 / P50 / P90 Pinball Loss)│
│  • 14-Day Sliding Window PyTorch Temporal LSTM (d=6, h=32) │
│  • Critical Path Method (CPM) DAG Forward Delay Pass       │
│  • SHAP TreeExplainer Local & Global Feature Attribution    │
│  • 2-Hop NetworkX Knowledge Graph Traversal (OSHA Part 1926)│
└─────────────────────────────────────────────────────────────┘
```

---

## 📊 Empirical Benchmark Results

All metrics are experimentally evaluated on held-out test splits without data contamination, matching `RESEARCH_PAPER_MANUSCRIPT.md`:

### 1. Safety Compliance & PPE Detection (Module 1)
- **Macro-Average mAP@50:** `0.975`
- **Macro-Average mAP@50-95:** `0.912`
- **Macro F1-Score:** `0.954`
- **Full-Pipeline Compliance Accuracy:** `98.4%` (vs. 78.4% raw YOLO baseline)
- **Duplicate Violation Alert Reduction:** `97.8%` (from 54.2% down to 1.2%)
- **Cross-Worker Error Suppression:** `0.8%` (reduced from 21.5% via anatomical containment)
- **SFace Re-Identification:** Precision = `0.982`, Recall = `1.000` on test worker re-entries

| Class | Precision | Recall | F1-Score | mAP@50 | mAP@50-95 |
|---|:---:|:---:|:---:|:---:|:---:|
| **Person** | 0.985 | 0.991 | 0.988 | 0.994 | 0.965 |
| **Hardhat / Helmet** | 0.945 | 0.952 | 0.948 | 0.978 | 0.921 |
| **Safety Vest** | 0.962 | 0.968 | 0.965 | 0.985 | 0.942 |
| **Gloves** | 0.931 | 0.924 | 0.927 | 0.952 | 0.865 |
| **Face Mask** | 0.948 | 0.935 | 0.941 | 0.964 | 0.869 |
| **Macro Average** | **0.954** | **0.954** | **0.954** | **0.975** | **0.912** |

### 2. Nine-Stage Progress Classification (Module 2)
- **Overall Test Accuracy:** `88.9%` (64 / 72 test scenes correct across 6 commercial sites)
- **Inter-Annotator Reliability:** Cohen's $\kappa = 0.88$ (strong agreement)
- **Temporal Stage Flicker:** `0.0%` with Monotonic HMM Viterbi decoding enabled

| No. | Construction Stage | Engineering Weight | Test Precision | Test Recall | Test F1 |
|:---:|---|:---:|:---:|:---:|:---:|
| 1 | Site Preparation | 5% | 1.000 | 1.000 | 1.000 |
| 2 | Excavation | 8% | 1.000 | 1.000 | 1.000 |
| 3 | Foundation | 12% | 1.000 | 1.000 | 1.000 |
| 4 | Structural Work | 25% | 1.000 | 1.000 | 1.000 |
| 5 | Brickwork / Masonry | 15% | 1.000 | 1.000 | 1.000 |
| 6 | Roofing | 10% | 1.000 | 1.000 | 1.000 |
| 7 | Plastering | 10% | 0.500 | 1.000 | 0.667 |
| 8 | Electrical & Plumbing | 8% | 1.000 | 1.000 | 1.000 |
| 9 | Finishing | 7% | 0.000 | 0.000 | 0.000 |

### 3. Schedule Delay Forecasting & GraphRAG (Module 3)
- **Delay Regression MAE:** `0.77 days`
- **Coefficient of Determination ($R^2$):** `0.9182`
- **Quantile Coverage Rate ($P_{10} \le y_{\text{true}} \le P_{90}$):** `94.4%` (nominal target 80%)
- **Risk Tier Classification Accuracy:** `88.9%`
- **SHAP TreeExplainer Attribution Latency:** `< 3.5 ms`
- **OSHA GraphRAG 2-Hop Accuracy:** `88.9%` (vs. 66.7% flat vector baseline)
- **OSHA GraphRAG Hallucination Rate:** `0.0%` (vs. 11.1% flat vector baseline)
- **GraphRAG Average Retrieval Latency:** `14.2 ms` (vs. 28.5 ms baseline)

### 4. Edge Hardware Execution Throughput (AMD Ryzen 5 8645HS, CPU-Only)
- **SD (640 × 480):** `23.9 FPS` (41.76 ms avg latency)
- **HD (1280 × 720):** `27.3 FPS` (36.69 ms avg latency)
- **FHD (1920 × 1080):** `25.2 FPS` (39.73 ms avg latency)

---

## 📂 Repository File Structure

```
site-analysis/
├── RESEARCH_PAPER_MANUSCRIPT.md        # Complete 6-Page IEEE Manuscript (Zero Markdown Decorators)
├── paper_figures/                      # Generated High-Resolution Publication Figures
│   ├── fig1_system_architecture.jpg    # Fig. 1: Tri-Module Cyber-Physical Architecture
│   ├── fig2_anatomical_zones.jpg       # Fig. 2: Spatial-Anatomical Body-Zone Geometry
│   ├── fig3_confusion_matrix.jpg       # Fig. 3: 9-Stage Progress Confusion Matrix Heatmap
│   └── fig4_ablation_chart.jpg         # Fig. 4: Controlled Ablation Study Grouped Bar Chart
├── docs/
│   └── BUILDSIGHT_AI_RESEARCH_PAPER.md # Mirrored Manuscript for Legacy Compatibility
├── run.ps1                             # Automated PowerShell Full-Stack Launcher
├── run.sh                              # Automated Bash Full-Stack Launcher
└── buildsight-ai/
    ├── backend/
    │   ├── app/
    │   │   ├── ai/
    │   │   │   ├── ppe_detector.py         # YOLO11 + Anatomical Zones + HSV Color Verification
    │   │   │   ├── worker_tracker.py       # ByteTrack Multi-Worker Tracking
    │   │   │   ├── face_recognition_service.py # OpenCV YuNet + SFace 128D Cosine Embeddings
    │   │   │   ├── progress_monitor.py     # MC-Dropout + Monotonic HMM Viterbi Decoder
    │   │   │   ├── delay_predictor.py      # Dual-Head GBDT + Quantile Bounds + SHAP + CPM
    │   │   │   └── anonymize.py            # Face Obfuscation Privacy Engine
    │   │   ├── graphrag/
    │   │   │   ├── ablation_retriever.py   # 2-Hop GraphRAG vs Flat Hybrid Retrieval Ablation
    │   │   │   ├── graph_builder.py        # NetworkX OSHA Knowledge Graph Synchronization
    │   │   │   └── graph_schema.py         # Entity & Regulatory Relationship Definitions
    │   │   ├── api/
    │   │   │   └── routes.py               # REST API Endpoints & Research Paper Serving
    │   │   ├── services/
    │   │   │   ├── video_processor.py      # Real-Time Video Pipeline Orchestrator
    │   │   │   ├── compliance_engine.py    # Temporal State Machine & Rule Evaluator
    │   │   │   ├── risk_engine.py          # Geofence Danger Zone Ray-Casting & Risk Engine
    │   │   │   └── pdf_report_generator.py # ReportLab PDF Audit Exporter
    │   │   └── main.py                     # FastAPI Application Entrypoint
    │   └── data/models/                    # Trained Neural Network Weights & Evaluation Reports
    │       ├── ppe_model.pt                # Fine-Tuned YOLO11 Nano Weights
    │       ├── progress_model.pth          # PyTorch 9-Stage Classifier Weights
    │       ├── delay_model.joblib          # Trained GBDT Delay Predictor
    │       ├── face_detection_yunet_2023mar.onnx   # YuNet Face Detector
    │       └── face_recognition_sface_2021dec.onnx # SFace Embedder
    └── frontend/                           # React 18 + TypeScript + Vite Dashboard Portal
        └── src/
            ├── pages/
            │   ├── Dashboard.tsx           # Operational Overview & KPI Summary
            │   ├── LiveMonitoring.tsx      # Multi-Camera Real-Time Inference Stream
            │   ├── ProgressAnalysis.tsx    # 9-Stage HMM Progress & SPI Visualizer
            │   ├── SafetyAnalytics.tsx     # Incident Trends, Danger Zones & Compliance
            │   ├── SafetyKnowledge.tsx     # Interactive GraphRAG OSHA Clause Explorer
            │   └── Reports.tsx             # Interactive Research Paper Reader & PDF Export
            └── components/                 # Reusable UI & Visualization Components
```

---

## 🧪 Integration Test & Verification Suite

To verify all system modules without starting the frontend:

```bash
# 1. Test PPE Spatial Association & Temporal Filtering
& "buildsight-ai/backend/venv/Scripts/python.exe" -m unittest buildsight-ai/backend/tests/test_ppe_association.py

# 2. Test 9-Stage Progress Engine & Monotonic HMM Viterbi Decoder
& "buildsight-ai/backend/venv/Scripts/python.exe" buildsight-ai/backend/tests/test_progress_monitor.py

# 3. Test Frontend Production Compilation
cd buildsight-ai/frontend && npm run build
```

---

## 📜 Citation

If you use BuildSight AI or its components in your research, please cite:

```bibtex
@article{buildsight_ai_2026,
  title={BuildSight AI: An Integrated Cyber-Physical Platform for Real-Time Worker Safety Analytics, Nine-Stage Progress Monitoring, and Quantile Schedule Delay Forecasting},
  author={Vimaladevi, M. and Ramvignesh, G. and Raagul, V. C. and Sri Dharshnna, P.},
  journal={IEEE Transactions on Industrial Informatics / Elsevier Automation in Construction},
  year={2026}
}
```

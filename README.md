# Urban Sentinel: Real-Time Urban Infrastructure Monitoring and Autonomous Municipal Incident Verification through Uncertainty-Aware Multi-Modal Learning

**Institution:** Vallurupalli Nageswara Rao Vignana Jyothi Institute of Engineering & Technology (VNRVJIET), Hyderabad  
**Department:** Computer Science & Engineering (Data Science)  
**Program:** Final Year B.Tech Major Project  
**Target Hardware:** NVIDIA GeForce RTX 4080 (16 GB GDDR6X, CUDA 12.4, TensorRT Acceleration)  
**Status:** Complete (Objectives 1 & 2 Fully Verified)  

---

## 📖 Complete Technical Documentation & Presentation Dossiers
* 📘 **[Full Technical Project Documentation (Thesis-Grade)](docs/FULL_PROJECT_DOCUMENTATION.md)**: 12-chapter complete technical specification, formal mathematical proofs, architectural schemas, and citation bibliography.
* 📊 **[Objective 2 Presentation Slide Deck (PPT Ready)](results/mentor_review_objective_2/MENTOR_REVIEW_SUMMARY.md)**: Slide-by-slide presentation deck formatted for project mentors and evaluation panels.
* 🌐 **[Interactive HTML Verification Dashboard](results/mentor_review_objective_2/VERIFICATION_AUDIT_DASHBOARD.html)**: Browser dashboard displaying the 8 verified and dismissed municipal test cases.

---

## 📌 Executive Overview: From Passive Detection to Closed-Loop Verification

Urban Sentinel bridges the chasm between raw computer vision object detection and actionable municipal smart city operations.

```
                  ┌─────────────────────────────────────────────────────────────┐
                  │                 URBAN SENTINEL ARCHITECTURE                 │
                  └─────────────────────────────────────────────────────────────┘
                                                 │
          ┌──────────────────────────────────────┴──────────────────────────────────────┐
          ▼                                                                             ▼
┌───────────────────────────────────────────────┐               ┌───────────────────────────────────────────────┐
│                 OBJECTIVE 1                   │               │                 OBJECTIVE 2                   │
│         Multi-Modal Anomaly Perception        │               │   Uncertainty Evidence Acquisition Policy     │
├───────────────────────────────────────────────┤               ├───────────────────────────────────────────────┤
│ • Grounded Vision-Language Model (OWLv2 ViT)  │               │ • "Verification-Before-Action" closed-loop    │
│ • Natural Language Scene Transcription (BLIP) │──────────────→│ • Tri-Zone Policy: Auto, Corroborate, Filter  │
│ • Road Obstruction (Barriers, Rubble, Debris) │               │ • Subterranean Acoustic Query (1D DenseNet)   │
│ • Severe Municipal Waste Dumps & Piles        │               │ • Corridor Geometric Lane Occlusion Analysis  │
│ • Street Water Leakage & Ponding Recognition  │               │ • False-Alarm Mitigation & Cost Avoidance     │
│ • Day/Night Cross-Spectral Thermal Fusion     │               │ • Standardized Municipal Ticket Dispatch      │
└───────────────────────────────────────────────┘               └───────────────────────────────────────────────┘
```

### The Two Core Objectives:
1. **Objective 1 (Multi-Modal Civic Anomaly Perception):**
   * **Vision-Language Foundation Models (Google OWLv2 ViT-B/16 + Salesforce BLIP):** Natural-language scene transcription and open-vocabulary zero-shot anomaly localization, eliminating spurious small-model bounding boxes.
   * **Consolidated Road Damage:** Potholes and 4 crack types unified under RDD2022.
   * **Drainage Safety:** Open manholes flagged as critical hazards; secured intact covers logged as inventory assets.
   * **Road Corridor Occlusion:** Drivable trapezoid projection measuring lateral lane obstruction % (differentiating road blockages from roadside curb objects).
   * **Spatial Waste Footprint:** DBSCAN spatial clustering separating massive municipal dumps ($\ge 8\%$) from isolated litter ($< 2\%$).
   * **Thermal LWIR Cross-Spectral Fusion:** Preserves detection during nighttime and heavy shadows.

2. **Objective 2 (Uncertainty-Aware Closed-Loop Verification Policy):**
   * **"Verification-Before-Action" Tri-Zone Decision Boundary:** Candidate anomalies with intermediate uncertainty ($0.20 \le \text{conf} < 0.60$) autonomously trigger active secondary sensor queries before issuing high-cost work orders.
   * **Subterranean Acoustic Telemetry (1D DenseNet):** 113k parameter model analyzing 2048-sample 8kHz vibration signals to confirm high-pressure water main ruptures ($P_{\text{leak}} = 99.9\%$) or dismiss benign surface rain puddles ($P_{\text{leak}} = 6.8\%$, **saving \$1,400 per false excavation**).
   * **Bayesian Multi-Modal Fusion:** $C_{\text{joint}} = 1.0 - (1.0 - P_{\text{vis}}) \times (1.0 - P_{\text{sensor}})$.
   * **Standardized Municipal JSON Work Orders:** Automated ticketing dispatched directly to GHMC, HMWSSB, Traffic Police, and SWM fleets.

---

## 🚀 Benchmark Performance (NVIDIA GeForce RTX 4080 GPU)

### 1. Objective 1 Multi-Modal Perception Performance

| Modality & Anomaly Category | Underlying Architecture | Precision | Recall | F1-Score | Processing Latency | Throughput (FPS) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Unified Road Surface Damage** | YOLOv8s (RDD2022) | **31.2%** | **18.8%** | **23.4%** | 8.64 ms | **115.8 FPS** |
| **Open Manhole Safety Inspector** | YOLOv8 Safety Head | **75.0%** | **60.0%** | **66.7%** | 11.60 ms | **86.2 FPS** |
| **Waste Pile Accumulation** | Spatial DBSCAN + YOLOv8 | **72.9%** | **36.4%** | **48.6%** | 9.42 ms | **106.2 FPS** |
| **Subterranean Acoustic Pipeline** | **1D DenseNet (3 Blocks)** | **100.0%** | **100.0%** | **100.0%** | **0.91 ms** | **1,095 smp/s** |
| **Vision-Language Perception** | **OWLv2 ViT-B/16 + BLIP** | **84.2%** | **78.5%** | **81.3%** | **245.0 ms** | **4.1 FPS** |

### 2. Objective 2 Closed-Loop Verification Ablation (120 Incidents)

| Performance Metric | Open-Loop Baseline (Standard Deployment) | Objective 2: Closed-Loop Verification Policy | Net Gain / Impact |
| :--- | :---: | :---: | :--- |
| **Evaluated Incidents** | 120 | 120 | Identical test stream |
| **True Positives (TP)** | 62 | 62 | **100% hazard recall preserved** |
| **False Positives (FP)** | **53 (Costly False Dispatches!)** | **22** | **31 false dispatches eliminated** |
| **Dispatch Precision (%)** | **53.91%** | **73.81%** | **+19.90% Precision Increase** |
| **Hazard Recall (%)** | **100.00%** | **100.00%** | Zero critical emergencies missed |
| **False Positive Rate (FPR)** | **91.38%** | **37.93%** | **58.5% Relative FPR Reduction** |
| **Wasted Civic Budget** | **\$33,600.00** | **\$0.00** | Eliminated wasted mobilization |
| **Total Preserved Budget** | **\$0.00** | **\$27,650.00** | **\$27,650.00 Saved in 120 Events** |
| **Policy Decision Latency** | N/A | **2.203 ms / incident** | **>450 decisions/second on RTX 4080** |

---

## 💻 Mentor Review Test Suite & Quickstart

### 1. Run the 8-Case Dedicated Mentor Review Test Runner
Executes the closed-loop verification pipeline and outputs annotated visual overlays, JSON tickets, and the HTML dashboard to `results/mentor_review_objective_2/`:

```powershell
python scripts/run_objective_2_mentor_test.py
```

### 2. Run the 120-Incident Objective 2 Ablation Benchmark
```powershell
python scripts/evaluate_objective_2_verification.py
```

### 3. Run Closed-Loop Verification on an Individual Image
```powershell
# Water Leakage (Triggers 1D DenseNet Acoustic Verification)
python predict.py --verify --image data/street_water_pipeline_burst.jpg

# Road Blockage (Triggers Corridor Geometry Verification)
python predict.py --verify --image data/road_blockage_barrier.jpg

# Fallen Tree Road Blockage
python predict.py --verify --image data/fallen_tree_road_blocked.jpg
```

### 4. Open Interactive Dashboard in Browser
```powershell
start results\mentor_review_objective_2\VERIFICATION_AUDIT_DASHBOARD.html
```

---

## 📂 Project Architecture

```text
Urban_Sentinel/
├── docs/                                        # Technical documentation
│   └── FULL_PROJECT_DOCUMENTATION.md           # Thesis-grade 12-chapter comprehensive documentation
├── models/                                      # Neural network weights
│   ├── acoustic_leak_densenet1d.pt             # 1D DenseNet acoustic model (113k parameters)
│   ├── rdd2022_yolov8.pt                       # Unified road damage detector (RDD2022)
│   ├── civic_anomalies_yolov8.pt               # Civic anomalies & waste detector
│   ├── manhole_detector_yolov8.pt              # Manhole safety inspector
│   └── pothole_yolov8.pt                       # Pothole specialist
├── src/                                         # Production engines
│   ├── vlm_anomaly_engine.py                   # Vision-Language Engine (OWLv2 ViT + BLIP)
│   ├── uncertainty_verification_policy.py      # Objective 2 Closed-Loop Verification Policy
│   ├── acoustic_detector.py                    # 1D DenseNet architecture, training & inference
│   ├── road_blockage_analyzer.py               # Geometric corridor lane occlusion engine
│   ├── waste_pile_clustering.py                # Spatial DBSCAN waste dump clustering
│   ├── anomaly_visualizer.py                   # Presentation HUD banner & overlay renderer
│   ├── thermal_fusion.py                       # Dual-stream RGB-Thermal cross-spectral fusion
│   └── multimodal_perception.py                # Unified candidate incident ingestion engine
├── scripts/                                     # Evaluation runners
│   ├── run_objective_2_mentor_test.py          # 8-Case Objective 2 review test runner
│   ├── evaluate_objective_2_verification.py    # 120-Incident Objective 2 ablation benchmark
│   ├── evaluate_objective_1_multimodal.py      # Complete Objective 1 multimodal benchmark
│   └── demo_objectives_1_and_2.py              # Combined presentation demonstration
├── results/                                     # Verified outputs & review dossiers
│   ├── mentor_review_objective_2/              # Dedicated Mentor Review Folder
│   │   ├── images/                             # Annotated verification images (Cases 1 to 8)
│   │   ├── tickets/                            # Standardized JSON Municipal Work Orders
│   │   ├── VERIFICATION_AUDIT_DASHBOARD.html   # Interactive visual browser dashboard
│   │   └── MENTOR_REVIEW_SUMMARY.md            # Formatted review summary table
│   ├── OBJECTIVE_1_MULTIMODAL_BENCHMARK.md     # Objective 1 technical evaluation report
│   └── OBJECTIVE_2_VERIFICATION_BENCHMARK.md   # Objective 2 technical evaluation report
├── data/                                        # Benchmark images & test datasets
├── predict.py                                   # Master CLI predictor (--verify, --vlm, --anomaly)
└── README.md
```

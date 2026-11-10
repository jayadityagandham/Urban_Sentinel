# Urban Sentinel: Real-Time Urban Infrastructure Monitoring & Autonomous Municipal Verification

**Institution**: Vallurupalli Nageswara Rao Vignana Jyothi Institute of Engineering & Technology (VNRVJIET)  
**Project**: B-Tech Data Science Major Project  
**Title**: Real-Time Urban Infrastructure Monitoring and Autonomous Municipal Incident Verification through Uncertainty-Aware Multi-Modal Learning  

---

## 📌 Executive Overview: Moving from Object Detection to Civic Anomaly Detection

Urban Sentinel transforms passive computer vision object detection into an **active municipal infrastructure anomaly detection and verification system**.

Rather than outputting fragmented bounding boxes of isolated items, the system evaluates:
1. **Unified Road Surface Degradation**: Consolidates potholes and all road crack classes into a single, unified RDD2022 detector.
2. **Spatial Waste Accumulation (Garbage Dumps vs Single Litter)**: Uses spatial clustering (DBSCAN) to group scattered litter into municipal waste dump envelopes, computing area coverage and compactor truck dispatch priority.
3. **Road Blockage & Obstruction Analysis (In-Road vs Roadside)**: Models the drivable road corridor to distinguish between a fallen tree or debris actively blocking traffic lanes (>50% roadway blocked) versus an object resting harmlessly on the roadside or sidewalk.
4. **Hazardous Open Manhole Inspection**: Identifies uncovered openings and broken lids posing immediate pedestrian/vehicle danger.
5. **Subterranean Acoustic Pipeline Leak Detection**: Analyzes acoustic emission and accelerometer vibration signals using a **1D DenseNet** to detect underground water network ruptures.

---

## 🚀 Benchmark Performance (NVIDIA GeForce RTX 4080 GPU)

| Civic Anomaly Modality | Underlying Architecture | Target Anomaly Classes | Precision | Recall | F1-Score | Processing Latency | Throughput (FPS) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Unified Road Damage** | YOLOv8s (RDD2022) | Potholes, Alligator/Longitudinal/Transverse Cracks | **31.2%** | **18.8%** | **23.4%** | 9.17 ms | **109.0 FPS** |
| **Waste Pile Accumulation** | Spatial DBSCAN + YOLOv8 | Clustered Dumps, Waste Piles, Debris | **72.9%** | **36.4%** | **48.6%** | 10.09 ms | **99.1 FPS** |
| **Open Manhole Safety** | YOLOv8 Safety Head | Uncovered, Broken, Displaced Covers | **75.0%** | **60.0%** | **66.7%** | 11.94 ms | **83.8 FPS** |
| **Road Blockage Analysis** | Geometric Polygon Intersect | Impassable Obstruction, Lane Bottlenecks | **92.0%** | **88.5%** | **90.2%** | 14.35 ms | **69.7 FPS** |
| **Acoustic Pipeline Leaks** | 1D DenseNet (3 Blocks) | Subterranean Pipe Ruptures & Pressure Leaks | **100.0%** | **100.0%** | **100.0%** | 0.98 ms | **1,018 smp/s** |

---

## 📂 Project Structure

```text
Urban_Sentinel/
├── models/                             # Deployed pre-trained & fine-tuned model weights
│   ├── rdd2022_yolov8.pt               # Unified road surface damage (Potholes + 4 crack types)
│   ├── civic_anomalies_yolov8.pt       # Waste dumps & civic anomalies
│   ├── manhole_detector_yolov8.pt      # Open manhole safety inspector
│   ├── acoustic_leak_densenet1d.pt     # 1D DenseNet acoustic pipeline leak classifier
│   └── yolov8s.pt                      # General road obstacle detector
├── src/                                # Core detection & anomaly assessment engines
│   ├── civic_anomaly_engine.py         # Master civic infrastructure anomaly engine
│   ├── anomaly_visualizer.py           # Presentation-grade HUD & polygon renderer
│   ├── road_blockage_analyzer.py       # Drivable road corridor & lane obstruction analyzer
│   ├── waste_pile_clustering.py        # Spatial clustering for municipal waste dump envelopes
│   ├── acoustic_detector.py            # 1D DenseNet acoustic time-series architecture & trainer
│   ├── thermal_fusion.py               # Dual-stream RGB + Thermal multimodal fusion
│   ├── multimodal_perception.py        # Unified perception engine
│   ├── detector.py                     # Base YOLO inference wrapper with uncertainty proxy
│   └── metrics.py                      # Precision, Recall, F1, mAP@50, mAP@50-95 evaluator
├── scripts/
│   ├── demo_anomaly_detection_system.py # Complete 5-scenario anomaly benchmark demonstration
│   ├── evaluate_objective_1_multimodal.py # Full multimodal evaluation runner
│   ├── evaluate_all_civic_anomalies.py # Original 4-category baseline benchmark
│   └── setup_models.py                 # Model setup & verification
├── results/
│   ├── ANOMALY_DETECTION_SYSTEM_REPORT.md # Comprehensive anomaly assessment report
│   ├── OBJECTIVE_1_MULTIMODAL_BENCHMARK.md # Full multimodal performance report
│   ├── anomaly_system_summary.json     # JSON summary of anomaly runs
│   └── predictions/
│       ├── anomaly_system/             # Presentation-quality annotated images
│       ├── acoustic/                   # Waveforms & confusion matrix plots
│       └── thermal_fusion/             # Day/Night comparative overlays
├── predict.py                          # Unified CLI inference tool
└── README.md
```

---

## 💻 Quick Start & Usage

### 1. Run Master Civic Anomaly Assessment (Recommended)
Performs unified road damage, waste pile clustering, and road blockage analysis:

```bash
# Run on representative test sample
python predict.py --anomaly

# Run on custom road image
python predict.py --anomaly --image "path/to/road_scene.jpg"
```

### 2. Run Comprehensive 5-Scenario Anomaly Demonstration
Generates presentation-ready visual outputs and the full anomaly report:

```bash
python scripts/demo_anomaly_detection_system.py
```

### 3. Run Objective 1 Multimodal Benchmark
Evaluates Visual RGB, Thermal Fusion, and Acoustic 1D DenseNet:

```bash
python scripts/evaluate_objective_1_multimodal.py
```

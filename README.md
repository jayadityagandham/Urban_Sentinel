# Urban Sentinel: Real-Time Urban Infrastructure Monitoring & Autonomous Verification

**Department**: VNR Vignana Jyothi Institute of Engineering & Technology (VNRVJIET)  
**Project**: B-Tech Data Science-C Major Project  
**Title**: Real-Time Urban Infrastructure Monitoring and Autonomous Municipal Incident Verification through Uncertainty-Aware Multi-Modal Learning  

---

## 📌 Project Overview
Urban Sentinel addresses the limitations of traditional municipal grievance redressal systems (delayed issue resolution, duplicate reports, high false alarm rates) by introducing an **uncertainty-aware verification-before-action framework**.

Rather than automatically issuing municipal tickets on raw computer vision detections, the system computes prediction uncertainty and acquires corroborative multi-modal evidence before initiating municipal action.

### Civic Infrastructure Anomalies Monitored:
1. **Garbage & Waste Accumulation**: Roadside dumps, overflowing bins, debris.
2. **Open & Damaged Manholes**: Uncovered manhole openings, broken lids, displaced covers.
3. **Road Cracks & Faults (RDD2022)**: Alligator cracking, transverse cracking, longitudinal cracking, road corruption.
4. **Potholes & Depressions**: Road surface pits and craters.

---

## 🚀 Benchmark Performance (NVIDIA RTX A2000 GPU)

All models were evaluated on real test datasets with ground-truth bounding box annotations:

| Anomaly Category | Target Defect Types | Precision | Recall | F1-Score | mAP@50 | Latency (GPU) | Frame Rate (FPS) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Garbage Accumulation** | Waste piles, trash bags | **72.86%** | **36.43%** | **48.57%** | **30.68%** | 16.52 ms | **60.5 FPS** |
| **Open & Damaged Manholes** | Uncovered, broken, loose lids | **75.00%** | **60.00%** | **66.67%** | **62.50%** | 18.35 ms | **54.5 FPS** |
| **Road Cracks (RDD2022)** | Alligator, transverse, longitudinal | **31.17%** | **18.75%** | **23.41%** | **8.00%** | 13.64 ms | **73.3 FPS** |
| **Potholes** | Potholes & depressions | **69.57%** | **12.50%** | **21.19%** | **9.14%** | 47.69 ms | **21.0 FPS** |

*All modules operate well above real-time thresholds ($>30$ FPS on GPU).*

---

## 📂 Project Structure

```text
Urban_Sentinel/
├── models/                     # Pre-trained Hugging Face YOLO weights
│   ├── civic_anomalies_yolov8.pt     # Garbage, Pothole, Open Manhole
│   ├── manhole_detector_yolov8.pt    # Manhole safety & cover inspector
│   ├── rdd2022_yolov8.pt             # Road cracks (RDD2022)
│   └── pothole_yolov8.pt             # Dedicated pothole detector
├── data/                       # Test datasets & ground-truth annotations
│   ├── garbage_test/           # 1,000+ test images + COCO annotations
│   └── pothole_test/           # 60 test images + YOLO ground-truth labels
├── src/                        # Core detection & evaluation engine
│   ├── detector.py             # GPU-accelerated detector with uncertainty proxy
│   ├── metrics.py              # Precision, Recall, F1, mAP@50, mAP@50-95
│   └── visualizer.py           # Bounding box & uncertainty tag renderer
├── scripts/
│   ├── evaluate_all_civic_anomalies.py  # Full 4-category benchmark script
│   ├── download_test_data.py            # Dataset downloader
│   └── setup_models.py                  # Model downloader
├── results/                    # Generated predictions & benchmark reports
│   ├── predictions/            # Annotated visual evidence images
│   ├── CIVIC_ANOMALIES_BENCHMARK.md     # Multi-class performance report
│   ├── PERFORMANCE_REPORT.md            # Initial evaluation report
│   ├── full_civic_benchmark_summary.json# Raw benchmark JSON metrics
│   └── metrics_summary.json             # Model metrics summary
├── predict.py                  # CLI demo tool for real-time inference
├── evaluate.py                 # Initial evaluation runner
└── README.md                   # Project documentation
```

---

## 💻 Quick Start & Usage

### 1. Requirements
* Python 3.10+
* PyTorch (`torch>=2.0`)
* `ultralytics`
* `opencv-python-headless`
* `Pillow`, `numpy`

### 2. Run Interactive Prediction
To test the models on any image:

```bash
# Test Garbage Accumulation
python predict.py --type garbage

# Test Open & Damaged Manholes
python predict.py --type manhole

# Test Road Cracks (RDD2022)
python predict.py --type rdd

# Test Potholes
python predict.py --type pothole

# Run all detectors on a specific custom image
python predict.py --type all --image "path/to/image.jpg"
```

### 3. Run Benchmark Evaluation
To re-run the GPU evaluation and generate updated metrics:

```bash
python scripts/evaluate_all_civic_anomalies.py
```
Output will be saved in `results/CIVIC_ANOMALIES_BENCHMARK.md` and `results/predictions/`.

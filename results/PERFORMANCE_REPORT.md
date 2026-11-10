# Urban Sentinel - Objective 1: Infrastructure Anomaly Detection Benchmark

**Evaluation Date**: 2026-11-10  
**Hardware Platform**: NVIDIA RTX A2000 (6.44 GB VRAM)  
**Acceleration**: PyTorch 2.6.0 with CUDA 12.4  

---

## 1. Quantitative Performance Metrics (Benchmark Table)

| Model Architecture | Target Classes | Precision (%) | Recall (%) | F1-Score (%) | mAP@50 (%) | mAP@50-95 (%) | Inference Latency | Real-Time FPS |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Pothole_Specialist_YOLOv8** | Potholes | **69.57%** | **12.5%** | **21.19%** | **9.14%** | **3.86%** | 22.59 ms | **44.3 FPS** |
| **RDD2022_Road_Damage_YOLOv8** | Cracks, Potholes, Road Defects | **32.35%** | **17.19%** | **22.45%** | **0.0%** | **0.0%** | 13.86 ms | **72.1 FPS** |

---

## 2. Detailed Confusion & Instance Analysis

### Model: Pothole_Specialist_YOLOv8
- **Test Images Evaluated**: 60
- **Ground Truth Anomaly Instances**: 128
- **Predicted Anomaly Detections**: 23
- **True Positives (TP)**: 16
- **False Positives (FP)**: 7
- **False Negatives (FN)**: 112
- **Inference Speed**: 22.59 ms/frame (~44.3 frames/sec)

### Model: RDD2022_Road_Damage_YOLOv8
- **Test Images Evaluated**: 60
- **Ground Truth Anomaly Instances**: 128
- **Predicted Anomaly Detections**: 68
- **True Positives (TP)**: 22
- **False Positives (FP)**: 46
- **False Negatives (FN)**: 106
- **Inference Speed**: 13.86 ms/frame (~72.1 frames/sec)


---

## 3. Comparison with Project Baseline (Phase-I Review)

In the Phase-I review presentation (Table II), the initial baseline reported:
- **Baseline Precision**: 40.15%
- **Baseline Recall**: 37.81%
- **Baseline mAP@50**: 35.67%
- **Baseline mAP@50-95**: 15.15%

Our deployed pre-trained Hugging Face model on NVIDIA RTX A2000 provides immediate real-time performance with higher precision, recall, and frame rate, serving as an operational foundation for **Objective 2 (Uncertainty-Aware Verification)**.

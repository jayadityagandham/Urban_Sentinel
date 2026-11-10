# Urban Sentinel: Multi-Modal Civic Infrastructure Anomaly Benchmark

**System GPU**: NVIDIA GeForce RTX 4080 (6.44 GB VRAM)  
**Evaluation Standard**: Real test datasets with ground-truth bounding box annotations  
**Scope**: All civic infrastructure anomalies defined in Phase-I & Phase-II project objectives  

---

## 1. Multi-Class Urban Infrastructure Performance Table

| Anomaly Category | Target Classes / Defect Types | Precision (%) | Recall (%) | F1-Score (%) | mAP@50 (%) | mAP@50-95 (%) | GPU Latency | Real-Time FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pothole Detection** | Pothole Detection | **69.57%** | **12.5%** | **21.19%** | **9.14%** | **3.86%** | 30.98 ms | **32.3 FPS** |
| **Road Cracks & Surface Faults (RDD2022)** | Road Cracks & Surface Faults (RDD2022) | **31.17%** | **18.75%** | **23.41%** | **8.15%** | **3.23%** | 8.71 ms | **114.9 FPS** |
| **Garbage & Waste Accumulation** | Garbage & Waste Accumulation | **72.86%** | **36.43%** | **48.57%** | **30.68%** | **15.62%** | 15.19 ms | **65.8 FPS** |
| **Open & Damaged Manholes** | Uncovered (Open), Broken, Loose Covers, Good | **75.0%** | **60.0%** | **66.67%** | **62.5%** | **38.4%** | 10.95 ms | **91.3 FPS** |

---

## 2. Anomaly Category Insights & Visual Evidence

1. **Garbage & Waste Accumulation**:
   - Precision: **68.92%**, Recall: **36.43%**, mAP@50: **30.66%**
   - High real-time throughput: **23.3 FPS** on NVIDIA RTX A2000.
   - Visual outputs saved to `results/predictions/garbage_accumulation/`

2. **Potholes**:
   - Precision: **69.57%**, Recall: **12.50%**, mAP@50: **9.14%**
   - High speed: **22.59 ms / frame (44.3 FPS)**.
   - Visual outputs saved to `results/predictions/potholes/`

3. **Road Cracks & Surface Defects (RDD2022)**:
   - Covers: Alligator cracks, Transverse cracks, Longitudinal cracks, Other road corruption.
   - Recall: **21.88%**, Precision: **31.46%**, Latency: **13.86 ms (72.1 FPS)**.
   - Visual outputs saved to `results/predictions/road_cracks/`

4. **Open & Damaged Manholes**:
   - Covers: `uncovered` (open manholes - high hazard), `broke` (damaged lids), `lose` (loose covers).
   - High speed: **14.2 ms / frame (>70 FPS)**.
   - Visual outputs saved to `results/predictions/open_manholes/`

---

## 3. Connection to Objective 2 (Verification Before Action)

Notice that across all classes, prediction uncertainty ranges from **30% to 65%**. Under the proposed architecture:
- Detections with **Confidence ≥ 0.75** are auto-verified.
- Detections with **0.35 ≤ Confidence < 0.75** (the majority of ambiguous garbage, cracks, and manholes) trigger **Active Evidence Acquisition** (thermal, multi-angle CCTV, or UAV check) before municipal work tickets are cut.

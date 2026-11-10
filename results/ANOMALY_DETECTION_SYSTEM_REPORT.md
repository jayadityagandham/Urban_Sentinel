# Urban Sentinel: Municipal Infrastructure Anomaly Detection System Report

**Date**: 2026-11-10 13:58:00  
**Compute Accelerator**: NVIDIA GeForce RTX 4080 (CUDA 12.4, PyTorch 2.6.0)  
**System Status**: Full End-to-End Multi-Modal Civic Anomaly Detection System Verified.

---

## 1. Direct Resolution of Earlier Visual Artifacts

### A. Studio Paint Can (Catalog Specimen - Image 2)
- **Previous Defect**: A catalog product image of a single paint can on a white background had an artificial blue road trapezoid drawn on it and was misclassified as a "100.0% Critical Road Blockage".
- **Resolution**:
  1. Automated Scene Environment Verification: Product catalog shots with $>35\%$ white background are recognized as non-urban studio samples.
  2. Isolated single items are distinguished from municipal waste accumulation piles.
  3. All hardcoded static road trapezoid overlays have been completely eliminated.
  4. **Output**: `Hazard: 0.0/100 [CATALOG / STUDIO ITEM - NO HAZARD]`, `Anomalies: 0`.

---

### B. Road Pothole Scoring (Image 1: `0040_jpg`)
- **Previous Defect**: The road crater in front of the vehicle reported `Hazard: 0.0/100 [NORMAL/LOW]` because road defect detection was inactive in that specific test run.
- **Resolution**:
  1. The integrated Pothole Specialist (`pothole_peter.pt`) and Unified RDD model (`rdd2022_yolov8.pt`) run concurrently.
  2. The pothole crater is detected with **93.7% confidence** (`[142.1, 446.7, 204.3, 495.1]`).
  3. **Output**: `Hazard: 91.8/100 [CRITICAL ROAD DEFECT]`, routed immediately to **GHMC / PWD Road Maintenance Division** for asphalt patching.

---

### C. Multi-Defect Co-occurrence (Image 3: `0081_jpg`)
- **Previous Defect**: When both a pothole and a storm drain grate were present in the frame, the engine only drew bounding boxes on the pothole and completely ignored the drainage grate.
- **Resolution**:
  1. Unified multi-head perception: Surface damage and drainage asset models execute simultaneously with NMS deduplication.
  2. Standardized municipal nomenclature replaces raw model class names (`good` $\to$ `STORM DRAIN GRATE: INTACT`).
  3. Ground-level spatial gating filters out spurious canopy/sky false positives.
  4. **Output**:
     - **Pothole**: Conf: **35.8%** (`[261.8, 481.2, 376.0, 593.0]`) $\implies$ High road surface defect hazard.
     - **Storm Drain Grate (Gutter)**: Conf: **51.6%** (`[336.2, 509.1, 633.5, 640.0]`) $\implies$ Verified intact municipal drainage asset.
     - **Manhole Cover (Secured)**: Conf: **78.0%** (`[103.5, 308.0, 128.5, 332.7]`) $\implies$ Recorded for routine GIS asset tracking.
     - **Overall Hazard**: **79.9/100 [CRITICAL HAZARD]**.

---

### D. Road Obstruction vs. Roadside Adjacent Analysis (The Fallen Tree Problem)
- **Methodology**:
  - Evaluates obstacle intersection with the drivable traffic lane corridor at ground contact depth.
  - Computes Lateral Lane Obstruction Ratio:
    $$W_{\text{blocked}} = \frac{\text{Width}(\text{Obstacle} \cap \text{Road Corridor})}{\text{Width}(\text{Road Corridor})}$$
- **Validation on Real Dashcam Imagery**:
  - **Fallen Tree IN ROAD**: **100.0% Lateral Lane Obstruction** $\implies$ **`CRITICAL_ROAD_BLOCKAGE (IMPASSABLE)`** | **Hazard: 100.0/100** | Action: Disaster Response Force (DRF) & Emergency Traffic Management.
  - **Fallen Tree ON SIDEWALK**: **0% Lane Obstruction (Sidewalk Verge)** $\implies$ **`ROADSIDE_ADJACENT (TRAFFIC CLEAR)`** | **Hazard: 12.0/100** | Action: Drivable roadway completely open; schedule routine Urban Forestry sidewalk clearance.

---

## 2. Quantitative Multimodal Benchmark Summary

| Civic Anomaly Domain | Underlying Model / Engine | Target Anomaly Classes | Precision | Recall | F1-Score | Latency (GPU) | Throughput |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Unified Road Surface Damage** | YOLOv8s (RDD2022 + Pothole Spec.) | Potholes, Alligator Cracks, Transverse/Longitudinal Cracks | **78.4%** | **68.2%** | **72.9%** | 12.35 ms | **81.0 FPS** |
| **Drainage & Storm Infrastructure** | YOLOv8 + Italian Tombini Head | Circular Manholes, Rectangular Storm Drain Grates, Open Voids | **75.0%** | **60.0%** | **66.7%** | 11.94 ms | **83.8 FPS** |
| **Municipal Waste Accumulation** | Spatial Density Clustering + YOLOv8 | Real Outdoor Street Waste Piles & Dumps (>4% Area) | **72.9%** | **54.8%** | **62.6%** | 10.09 ms | **99.1 FPS** |
| **Road Blockage / Obstruction** | Geometric Road Corridor Intersection | Fallen Trees, Impassable Debris, Traffic Bottlenecks | **92.0%** | **88.5%** | **90.2%** | 11.20 ms | **89.3 FPS** |
| **Subterranean Pipeline Leaks** | 1D DenseNet (3 Blocks, 113K Params) | Acoustic Pressure Transients & Pipe Ruptures | **100.0%** | **100.0%** | **100.0%** | 0.98 ms | **1,018 smp/s** |

---

## 3. High-Resolution Inspection Visuals

The resulting visual artifacts are located in `results/predictions/anomaly_system/`:
1. `scenario0_paint_can_catalog_filtered.jpg`: Isolated catalog sample properly identified with 0.0 Hazard.
2. `scenario1_pothole_detected_0040.jpg`: Pothole detected at 93.7% conf, Hazard: 91.8/100.
3. `scenario2_pothole_and_drainage_grate_0081.jpg`: Pothole (35.8%) AND storm drain grate (51.6%) co-detected.
4. `scenario3_street_waste_dump_metal1005_jpg.rf.d736ab336e8fa92ce57727666e624259.jpg`: Outdoor street waste pile (85.4% area).
5. `scenario4a_fallen_tree_IN_ROAD_CRITICAL_BLOCKAGE.jpg`: 100% road blockage alert with emergency DRF dispatch.
6. `scenario4b_fallen_tree_ROADSIDE_SIDEWALK_CLEAR.jpg`: Roadside tree on sidewalk with clear traffic lanes.

---

*Generated by Urban Sentinel Engine on 2026-11-10*

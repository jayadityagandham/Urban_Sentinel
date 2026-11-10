"""
Urban Sentinel - Master Civic Anomaly Detection & Assessment Engine
Converts raw object detections into Actionable Urban Infrastructure Anomaly Incidents.

Replaces isolated object-detection logic with holistic civic anomaly understanding:
1. Unified Road Surface Damage (Potholes + 4 crack categories in one model)
2. Spatial Waste Pile & Dump Accumulation (Clustered litter into municipal grievances)
3. Road Obstruction & Lane Blockage Analysis (Differentiates in-road blockages from roadside objects)
4. Open & Damaged Manhole Hazard Inspection (Direct public safety hazard)
5. Underground Acoustic Pipeline Rupture Detection (1D DenseNet time-series)

Computes Urban Hazard Index (0 - 100), Verification Verdict, and Departmental Routing.
"""

import time
import uuid
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Union
import numpy as np
import cv2
import torch
from ultralytics import YOLO

from src.waste_pile_clustering import WastePileClusterer
from src.road_blockage_analyzer import RoadBlockageAnalyzer
from src.acoustic_detector import AcousticLeakDetector


class CivicAnomalyEngine:
    """
    End-to-end Urban Infrastructure Anomaly Detection and Assessment System.
    """
    def __init__(
        self,
        models_dir: Union[str, Path] = None,
        device: str = None,
        conf_threshold: float = 0.20
    ):
        self.models_dir = Path(models_dir) if models_dir else Path(__file__).resolve().parent.parent / "models"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.conf_threshold = conf_threshold

        print(f"[CivicAnomalyEngine] Initializing on {self.device}...")

        # 1. Unified Road Surface Damage Model (RDD2022: Potholes + Cracks)
        rdd_path = self.models_dir / "rdd2022_yolov8.pt"
        self.road_model = YOLO(str(rdd_path)).to(self.device) if rdd_path.exists() else None
        if self.road_model:
            print(f"  * Unified Road Damage Model loaded: {list(self.road_model.names.values())}")

        # 2. Civic Anomalies & Waste Model
        civic_path = self.models_dir / "civic_anomalies_yolov8.pt"
        self.civic_model = YOLO(str(civic_path)).to(self.device) if civic_path.exists() else None

        # 3. Dedicated Manhole Safety Model
        manhole_path = self.models_dir / "manhole_detector_yolov8.pt"
        self.manhole_model = YOLO(str(manhole_path)).to(self.device) if manhole_path.exists() else None

        # 4. General Obstacle Model (COCO YOLOv8s for vehicles, trees, benches, objects blocking road)
        coco_path = self.models_dir / "yolov8s.pt"
        self.obstacle_model = YOLO(str(coco_path)).to(self.device) if coco_path.exists() else None

        # 5. Acoustic Pipeline Leak Detector (1D DenseNet)
        self.acoustic_detector = AcousticLeakDetector(device=self.device)
        acoustic_weights = self.models_dir / "acoustic_leak_densenet1d.pt"
        if acoustic_weights.exists():
            from src.acoustic_detector import DenseNet1D
            model = DenseNet1D(in_channels=1, num_classes=2).to(self.device)
            model.load_state_dict(torch.load(str(acoustic_weights), map_location=self.device, weights_only=True))
            self.acoustic_detector.model = model
            print(f"  * Acoustic 1D DenseNet loaded from {acoustic_weights.name}")

        # Sub-Engines
        self.waste_clusterer = WastePileClusterer(proximity_threshold=0.18, min_pile_items=2)
        self.blockage_analyzer = RoadBlockageAnalyzer()

        print("[CivicAnomalyEngine] All anomaly modules initialized successfully.\n")

    def inspect_scene(
        self,
        image: Union[np.ndarray, str, Path],
        detect_road_damage: bool = True,
        detect_waste_piles: bool = True,
        detect_manholes: bool = True,
        detect_blockages: bool = True,
        location: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Runs comprehensive civic infrastructure anomaly inspection on an image.

        Returns:
            Dictionary containing:
            - anomalies: List of graded civic anomaly incidents
            - road_damage_summary: Unified road surface defects
            - waste_piles: Clustered waste accumulation piles
            - blockage_assessments: Lane obstruction and road blockage evaluations
            - manhole_safety: Hazardous open/broken manhole alerts
            - overall_scene_hazard: 0 - 100 aggregate urban risk score
            - execution_latency_ms: Total GPU processing time
        """
        if isinstance(image, (str, Path)):
            img = cv2.imread(str(image))
            if img is None:
                raise ValueError(f"Could not load image: {image}")
        else:
            img = image.copy()

        img_h, img_w = img.shape[:2]
        t0 = time.perf_counter()

        anomalies = []
        road_damage_list = []
        raw_waste_items = []
        manhole_list = []
        blockage_candidates = []

        # ── 1. Unified Road Surface Damage (RDD2022) ──
        if detect_road_damage and self.road_model:
            res_rdd = self.road_model.predict(img, conf=0.18, device=self.device, verbose=False)[0]
            if res_rdd.boxes is not None and len(res_rdd.boxes) > 0:
                for b in res_rdd.boxes:
                    box = [round(float(c), 2) for c in b.xyxy[0].cpu().numpy().tolist()]
                    conf = float(b.conf[0])
                    cls_id = int(b.cls[0])
                    name = self.road_model.names.get(cls_id, "road_damage")

                    road_damage_list.append({
                        "bbox": box,
                        "defect_type": name,
                        "confidence": round(conf, 4),
                        "uncertainty": round(1.0 - conf, 4)
                    })

                    # Formulate Civic Anomaly
                    is_pothole = "pothole" in name.lower()
                    severity = "HIGH" if is_pothole else "MEDIUM"
                    hazard = round(65.0 + conf * 25.0 if is_pothole else 40.0 + conf * 20.0, 1)

                    anomalies.append({
                        "anomaly_id": f"ROAD-{len(anomalies)+1:02d}",
                        "category": "ROAD_SURFACE_FAILURE",
                        "title": f"Road Surface Defect: {name.title()}",
                        "defect_type": name,
                        "bbox": box,
                        "confidence": round(conf, 4),
                        "uncertainty": round(1.0 - conf, 4),
                        "severity": severity,
                        "hazard_index": hazard,
                        "verification_status": "AUTO_VERIFIED" if conf >= 0.75 else "NEEDS_CORROBORATION",
                        "department": "Greater Hyderabad Municipal Corporation (GHMC) - Roads Division",
                        "action": f"Deploy asphalt repair crew to patch {name.lower()}."
                    })

        # ── 2. Waste Accumulation & Pile Clustering ──
        if detect_waste_piles and self.civic_model:
            res_civic = self.civic_model.predict(img, conf=0.18, device=self.device, verbose=False)[0]
            if res_civic.boxes is not None and len(res_civic.boxes) > 0:
                for b in res_civic.boxes:
                    name = self.civic_model.names.get(int(b.cls[0]), "")
                    box = [round(float(c), 2) for c in b.xyxy[0].cpu().numpy().tolist()]
                    conf = float(b.conf[0])
                    if "waste" in name.lower():
                        raw_waste_items.append({"bbox": box, "confidence": conf, "class_name": "waste_item"})

            # Cluster individual items into cohesive piles
            piles = self.waste_clusterer.cluster_waste_items(raw_waste_items, (img_h, img_w))
            for pile in piles:
                anomalies.append({
                    "anomaly_id": f"WASTE-{len(anomalies)+1:02d}",
                    "category": "WASTE_ACCUMULATION_PILE",
                    "title": f"Civic Grievance: {pile['anomaly_type'].replace('_', ' ').title()}",
                    "defect_type": "waste_pile",
                    "bbox": pile["envelope_bbox"],
                    "item_count": pile["item_count"],
                    "pile_area_pct": pile["pile_area_pct"],
                    "confidence": pile["mean_confidence"],
                    "uncertainty": pile["uncertainty"],
                    "severity": "CRITICAL" if pile["anomaly_type"] == "SEVERE_MUNICIPAL_DUMP" else "HIGH" if pile["anomaly_type"] == "MODERATE_WASTE_PILE" else "LOW",
                    "hazard_index": pile["hazard_score"],
                    "verification_status": "AUTO_VERIFIED" if pile["mean_confidence"] >= 0.70 else "NEEDS_CORROBORATION",
                    "department": "Solid Waste Management Division (SWM)",
                    "action": pile["action_required"]
                })
                # Add to blockage analysis candidates
                blockage_candidates.append({
                    "bbox": pile["envelope_bbox"],
                    "class_name": "garbage_dump",
                    "confidence": pile["mean_confidence"]
                })
        else:
            piles = []

        # ── 3. Open & Damaged Manhole Safety Inspection ──
        if detect_manholes and self.manhole_model:
            res_mh = self.manhole_model.predict(img, conf=0.15, device=self.device, verbose=False)[0]
            if res_mh.boxes is not None and len(res_mh.boxes) > 0:
                for b in res_mh.boxes:
                    name = self.manhole_model.names.get(int(b.cls[0]), "")
                    box = [round(float(c), 2) for c in b.xyxy[0].cpu().numpy().tolist()]
                    conf = float(b.conf[0])

                    if name.lower() in ["uncovered", "broke", "lose"]:
                        is_open = name.lower() == "uncovered"
                        hazard = round(88.0 + conf * 12.0 if is_open else 65.0 + conf * 15.0, 1)

                        anomalies.append({
                            "anomaly_id": f"MANHOLE-{len(anomalies)+1:02d}",
                            "category": "OPEN_MANHOLE_HAZARD",
                            "title": f"Public Safety Alert: Manhole Lid {name.upper()}",
                            "defect_type": f"manhole_{name}",
                            "bbox": box,
                            "confidence": round(conf, 4),
                            "uncertainty": round(1.0 - conf, 4),
                            "severity": "CRITICAL" if is_open else "HIGH",
                            "hazard_index": hazard,
                            "verification_status": "AUTO_VERIFIED" if conf >= 0.65 else "NEEDS_CORROBORATION",
                            "department": "Hyderabad Metropolitan Water Supply & Sewerage Board (HMWSSB)",
                            "action": "Immediate emergency barricading and cover installation."
                        })
                        manhole_list.append({"bbox": box, "status": name, "confidence": conf})

        # ── 4. Obstacle Detection & Road Blockage Analysis ──
        if detect_blockages and self.obstacle_model:
            # Detect potential road obstacles (vehicles, objects, trees/plants, benches, barriers)
            res_obs = self.obstacle_model.predict(img, conf=0.20, device=self.device, verbose=False)[0]
            if res_obs.boxes is not None and len(res_obs.boxes) > 0:
                for b in res_obs.boxes:
                    cls_name = self.obstacle_model.names.get(int(b.cls[0]), "")
                    # Obstacle classes that can impede traffic
                    if cls_name in ["car", "truck", "bus", "stop sign", "bench", "potted plant", "motorcycle", "bicycle"]:
                        box = [round(float(c), 2) for c in b.xyxy[0].cpu().numpy().tolist()]
                        conf = float(b.conf[0])
                        blockage_candidates.append({
                            "bbox": box,
                            "class_name": cls_name,
                            "confidence": conf
                        })

        # Run spatial blockage analysis
        blockage_assessments = self.blockage_analyzer.analyze_scene_blockages(
            blockage_candidates, (img_h, img_w)
        )

        for b in blockage_assessments:
            if b["blockage_status"] != "ROADSIDE_ADJACENT":
                is_crit = b["blockage_status"] == "CRITICAL_ROAD_BLOCKAGE"
                anomalies.append({
                    "anomaly_id": f"BLOCK-{len(anomalies)+1:02d}",
                    "category": "ROAD_BLOCKAGE_HAZARD",
                    "title": f"Traffic Obstruction: {b['object_label'].title()} ({b['lane_blockage_pct']}% Lane Blocked)",
                    "defect_type": f"blockage_{b['object_label']}",
                    "bbox": b["bbox"],
                    "confidence": b["confidence"],
                    "uncertainty": b["uncertainty"],
                    "lane_blockage_pct": b["lane_blockage_pct"],
                    "traffic_impact": b["traffic_impact"],
                    "severity": "CRITICAL" if is_crit else "HIGH",
                    "hazard_index": b["hazard_score"],
                    "verification_status": "AUTO_VERIFIED" if b["confidence"] >= 0.70 else "NEEDS_CORROBORATION",
                    "department": "Disaster Response Force (DRF) & Traffic Enforcement",
                    "action": b["action_required"]
                })

        # ── Compute Overall Scene Risk ──
        if anomalies:
            max_hazard = max(a["hazard_index"] for a in anomalies)
            avg_hazard = float(np.mean([a["hazard_index"] for a in anomalies]))
            overall_hazard = round(0.7 * max_hazard + 0.3 * avg_hazard, 1)
        else:
            overall_hazard = 0.0

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        fps = round(1000.0 / latency_ms, 1) if latency_ms > 0 else 0.0

        return {
            "image_shape": (img_h, img_w),
            "anomalies": anomalies,
            "anomaly_count": len(anomalies),
            "overall_scene_hazard": overall_hazard,
            "road_damage": road_damage_list,
            "waste_piles": piles,
            "blockage_assessments": blockage_assessments,
            "manhole_alerts": manhole_list,
            "latency_ms": latency_ms,
            "fps": fps,
            "location": location or {"lat": 17.4535, "lng": 78.3772, "zone": "Hyderabad-West"}
        }

    def inspect_acoustic_sensor(self, signal: np.ndarray, sensor_id: str = "pipe_sensor_01") -> Dict[str, Any]:
        """Runs acoustic pipeline leak assessment on 1D time-series."""
        pred = self.acoustic_detector.predict_signal(signal)
        is_leak = pred["class_name"] == "leak"

        anomaly = None
        if is_leak:
            hazard = round(85.0 + pred["confidence"] * 15.0, 1)
            anomaly = {
                "anomaly_id": f"ACOUSTIC-{sensor_id}",
                "category": "UNDERGROUND_PIPELINE_LEAK",
                "title": f"Underground Water Pipeline Rupture Detected at {sensor_id}",
                "defect_type": "pipeline_rupture",
                "sensor_id": sensor_id,
                "confidence": pred["confidence"],
                "uncertainty": pred["uncertainty"],
                "leak_probability": pred["leak_probability"],
                "severity": "CRITICAL",
                "hazard_index": hazard,
                "verification_status": "AUTO_VERIFIED" if pred["confidence"] >= 0.85 else "NEEDS_CORROBORATION",
                "department": "Hyderabad Metropolitan Water Supply & Sewerage Board (HMWSSB)",
                "action": "Immediate acoustic leak correlation, pressure isolation valve shutdown, and excavation dispatch."
            }

        return {
            "sensor_id": sensor_id,
            "is_anomaly": is_leak,
            "anomaly": anomaly,
            "prediction_details": pred
        }

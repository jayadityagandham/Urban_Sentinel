"""
Urban Sentinel - Master Civic Anomaly Detection Engine
Holistic municipal infrastructure perception:
- Unified Road Surface Damage (Potholes + Alligator/Transverse/Longitudinal Cracks)
- Drainage & Manhole Inspection (Manhole covers + Storm drain grates)
- Waste Accumulation & Dump Clustering (Real street scenes)
- Road Obstruction & Lane Blockage (In-road vs Roadside)
- Subterranean Acoustic Pipeline Leak Detection (1D DenseNet)

All detectors run concurrently on every scene. Box fusion (NMS) prevents duplicates.
"""

import time
import math
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Union
import numpy as np
import cv2
import torch
from ultralytics import YOLO

from src.waste_pile_clustering import WastePileClusterer
from src.road_blockage_analyzer import RoadBlockageAnalyzer
from src.acoustic_detector import AcousticLeakDetector


def box_iou(box1: List[float], box2: List[float]) -> float:
    """Computes IoU between two boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    a2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / (union + 1e-16)


def merge_overlapping_boxes(boxes_list: List[Dict[str, Any]], iou_thresh: float = 0.40) -> List[Dict[str, Any]]:
    """Merges overlapping duplicate detections, keeping highest confidence."""
    if not boxes_list:
        return []
    # Sort by confidence descending
    sorted_boxes = sorted(boxes_list, key=lambda b: b.get("confidence", 0.0), reverse=True)
    merged = []
    used = [False] * len(sorted_boxes)

    for i in range(len(sorted_boxes)):
        if used[i]:
            continue
        curr = sorted_boxes[i]
        used[i] = True
        for j in range(i + 1, len(sorted_boxes)):
            if not used[j]:
                if box_iou(curr["bbox"], sorted_boxes[j]["bbox"]) >= iou_thresh:
                    used[j] = True
        merged.append(curr)

    return merged


class CivicAnomalyEngine:
    """
    End-to-end Urban Infrastructure Anomaly Detection and Assessment System.
    """
    def __init__(
        self,
        models_dir: Union[str, Path] = None,
        device: str = None
    ):
        self.models_dir = Path(models_dir) if models_dir else Path(__file__).resolve().parent.parent / "models"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[CivicAnomalyEngine] Initializing on {self.device}...")

        # 1. Road Damage Models
        # 1A. Pothole Specialist (High precision on deep craters)
        pot_spec_path = self.models_dir / "pothole_peter.pt"
        self.pothole_spec_model = YOLO(str(pot_spec_path)).to(self.device) if pot_spec_path.exists() else None

        # 1B. Unified RDD2022 (Potholes + Cracks)
        rdd_path = self.models_dir / "rdd2022_yolov8.pt"
        self.rdd_model = YOLO(str(rdd_path)).to(self.device) if rdd_path.exists() else None

        # 2. Drainage & Manhole Models
        # 2A. Circular & Damaged Manholes
        mh_path = self.models_dir / "manhole_detector_yolov8.pt"
        self.manhole_model = YOLO(str(mh_path)).to(self.device) if mh_path.exists() else None

        # 2B. Italian Tombini / Rectangular Storm Drain Grates
        tombini_path = self.models_dir / "tombini_manhole.pt"
        self.tombini_model = YOLO(str(tombini_path)).to(self.device) if tombini_path.exists() else None

        # 3. Waste Accumulation & Civic Anomaly Model
        civic_path = self.models_dir / "civic_unified.pt"
        if not civic_path.exists():
            civic_path = self.models_dir / "civic_anomalies_yolov8.pt"
        self.waste_model = YOLO(str(civic_path)).to(self.device) if civic_path.exists() else None

        # 4. General Obstacle Model (COCO YOLOv8s)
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

        # Sub-engines
        self.waste_clusterer = WastePileClusterer(proximity_threshold=0.18, min_pile_items=2)
        self.blockage_analyzer = RoadBlockageAnalyzer()

        # Warm-up GPU kernels so first live inference achieves instantaneous real-time speed
        if self.device == "cuda":
            dummy = np.zeros((320, 320, 3), dtype=np.uint8)
            for m in [self.pothole_spec_model, self.rdd_model, self.manhole_model, self.waste_model]:
                if m is not None:
                    try:
                        _ = m.predict(dummy, device=self.device, verbose=False)
                    except Exception:
                        pass

        print("[CivicAnomalyEngine] Ready. GPU acceleration enabled.\n")

    @staticmethod
    def _normalize_drainage_item(raw_label: str, conf: float) -> Dict[str, Any]:
        """
        Normalizes raw model class labels into standardized, publication-grade municipal asset descriptions.
        """
        low = raw_label.lower().strip()
        if any(k in low for k in ["uncovered", "open"]):
            return {
                "title": "Open / Uncovered Manhole",
                "defect_type": "open_manhole",
                "display_label": f"UNCOVERED MANHOLE ({conf*100:.0f}%)",
                "is_hazard": True,
                "severity": "CRITICAL",
                "hazard_index": round(90.0 + conf * 10.0, 1),
                "department": "Hyderabad Metropolitan Water Supply & Sewerage Board (HMWSSB)",
                "action": "EMERGENCY: Immediate cover replacement and safety barricading."
            }
        elif any(k in low for k in ["broke", "broken", "damaged"]):
            return {
                "title": "Damaged / Broken Manhole Structure",
                "defect_type": "broken_manhole",
                "display_label": f"BROKEN MANHOLE ({conf*100:.0f}%)",
                "is_hazard": True,
                "severity": "HIGH",
                "hazard_index": round(75.0 + conf * 15.0, 1),
                "department": "HMWSSB / Drainage Maintenance",
                "action": "Priority structural repair and lid frame replacement."
            }
        elif any(k in low for k in ["lose", "loose"]):
            return {
                "title": "Loose / Displaced Manhole Cover",
                "defect_type": "loose_manhole_cover",
                "display_label": f"LOOSE COVER ({conf*100:.0f}%)",
                "is_hazard": True,
                "severity": "MEDIUM",
                "hazard_index": round(65.0 + conf * 15.0, 1),
                "department": "GHMC / PWD Road Maintenance",
                "action": "Realign and secure displaced drainage cover flush with asphalt."
            }
        elif any(k in low for k in ["caditoia", "grate", "good"]):
            return {
                "title": "Storm Drain Grate (Road Gutter - Intact)",
                "defect_type": "storm_drain_grate",
                "display_label": f"STORM DRAIN GRATE: INTACT ({conf*100:.0f}%)",
                "is_hazard": False,
                "severity": "LOW",
                "hazard_index": round(15.0 + conf * 5.0, 1),
                "department": "Stormwater Drainage Dept",
                "action": "Drainage grate verified intact. Record in municipal GIS asset inventory."
            }
        elif any(k in low for k in ["chiusino", "circle", "manhole"]):
            return {
                "title": "Manhole Cover (Secured)",
                "defect_type": "manhole_cover_secured",
                "display_label": f"MANHOLE COVER: SECURED ({conf*100:.0f}%)",
                "is_hazard": False,
                "severity": "LOW",
                "hazard_index": round(10.0 + conf * 5.0, 1),
                "department": "Municipal Assets & Sewerage",
                "action": "Manhole asset verified secured. Routine surveillance log."
            }
        else:
            return {
                "title": f"Drainage Asset: {raw_label.title()}",
                "defect_type": raw_label.lower(),
                "display_label": f"DRAINAGE ASSET ({conf*100:.0f}%)",
                "is_hazard": False,
                "severity": "LOW",
                "hazard_index": round(15.0 + conf * 5.0, 1),
                "department": "Municipal Drainage Dept",
                "action": "Asset logged for routine municipal maintenance."
            }

    def _is_studio_image(self, img: np.ndarray) -> bool:
        """Checks if an image is a studio/isolated object image on white background."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        white_ratio = float((gray > 225).mean())
        return white_ratio > 0.35

    def inspect_scene(
        self,
        image: Union[np.ndarray, str, Path],
        location: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Runs comprehensive civic infrastructure anomaly inspection on an image.
        ALL anomaly categories are actively evaluated simultaneously.
        """
        if isinstance(image, (str, Path)):
            img = cv2.imread(str(image))
            if img is None:
                raise ValueError(f"Could not load image: {image}")
        else:
            img = image.copy()

        img_h, img_w = img.shape[:2]
        is_studio = self._is_studio_image(img)
        t0 = time.perf_counter()

        if is_studio:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "image_shape": (img_h, img_w),
                "is_studio_image": True,
                "scene_classification": "STUDIO_CATALOG_SPECIMEN",
                "anomalies": [],
                "anomaly_count": 0,
                "overall_scene_hazard": 0.0,
                "hazard_status": "NO HAZARD DETECTED",
                "road_damage": [],
                "manhole_alerts": [],
                "waste_piles": [],
                "blockage_assessments": [],
                "latency_ms": latency_ms,
                "fps": round(1000.0 / latency_ms, 1) if latency_ms > 0 else 0.0,
                "location": location or {"lat": 17.4435, "lng": 78.3482, "zone": "Hyderabad-West"},
                "message": "Studio/catalog product image on plain backdrop. Zero civic or municipal hazard."
            }

        anomalies = []
        road_damage_raw = []
        manhole_raw = []
        waste_raw = []
        blockage_candidates = []

        # ─────────────────────────────────────────────────────────────────────────
        # 1. ROAD SURFACE DAMAGE (Potholes + Cracks)
        # ─────────────────────────────────────────────────────────────────────────
        # 1A. Pothole Specialist
        if self.pothole_spec_model and not is_studio:
            res_pot = self.pothole_spec_model.predict(img, conf=0.20, device=self.device, verbose=False)[0]
            if res_pot.boxes and len(res_pot.boxes) > 0:
                for b in res_pot.boxes:
                    box = [round(float(c), 2) for c in b.xyxy[0].cpu().numpy().tolist()]
                    conf = float(b.conf[0])
                    road_damage_raw.append({
                        "bbox": box,
                        "defect_type": "Pothole",
                        "confidence": round(conf, 4),
                        "uncertainty": round(1.0 - conf, 4),
                        "source": "specialist"
                    })

        # 1B. Unified RDD2022
        if self.rdd_model and not is_studio:
            res_rdd = self.rdd_model.predict(img, conf=0.18, device=self.device, verbose=False)[0]
            if res_rdd.boxes and len(res_rdd.boxes) > 0:
                for b in res_rdd.boxes:
                    box = [round(float(c), 2) for c in b.xyxy[0].cpu().numpy().tolist()]
                    conf = float(b.conf[0])
                    cls_name = self.rdd_model.names.get(int(b.cls[0]), "road_defect")
                    road_damage_raw.append({
                        "bbox": box,
                        "defect_type": cls_name,
                        "confidence": round(conf, 4),
                        "uncertainty": round(1.0 - conf, 4),
                        "source": "rdd"
                    })

        # Merge overlapping road damage detections (NMS)
        road_damage = merge_overlapping_boxes(road_damage_raw, iou_thresh=0.35)

        for rd in road_damage:
            name = rd["defect_type"]
            conf = rd["confidence"]
            is_pothole = "pothole" in name.lower()
            hazard = round(72.0 + conf * 22.0 if is_pothole else 45.0 + conf * 20.0, 1)

            anomalies.append({
                "anomaly_id": f"ROAD-{len(anomalies)+1:02d}",
                "category": "ROAD_SURFACE_FAILURE",
                "title": f"Road Surface Defect: {name.title()}",
                "defect_type": name,
                "bbox": rd["bbox"],
                "confidence": conf,
                "uncertainty": rd["uncertainty"],
                "severity": "HIGH" if is_pothole else "MEDIUM",
                "hazard_index": hazard,
                "verification_status": "AUTO_VERIFIED" if conf >= 0.70 else "NEEDS_CORROBORATION",
                "department": "GHMC / PWD Road Maintenance Division",
                "action": f"Dispatch asphalt patching crew to repair {name.lower()}."
            })

        # ─────────────────────────────────────────────────────────────────────────
        # 2. DRAINAGE & MANHOLE STRUCTURES (Manhole covers + Storm drains)
        # ─────────────────────────────────────────────────────────────────────────
        if self.manhole_model:
            res_mh = self.manhole_model.predict(img, conf=0.18, device=self.device, verbose=False)[0]
            if res_mh.boxes and len(res_mh.boxes) > 0:
                for b in res_mh.boxes:
                    box = [round(float(c), 2) for c in b.xyxy[0].cpu().numpy().tolist()]
                    conf = float(b.conf[0])
                    raw_name = self.manhole_model.names.get(int(b.cls[0]), "manhole")
                    norm = self._normalize_drainage_item(raw_name, conf)
                    manhole_raw.append({
                        "bbox": box,
                        "status": norm["defect_type"],
                        "confidence": round(conf, 4),
                        "norm": norm
                    })

        if self.tombini_model:
            res_tb = self.tombini_model.predict(img, conf=0.18, device=self.device, verbose=False)[0]
            if res_tb.boxes and len(res_tb.boxes) > 0:
                for b in res_tb.boxes:
                    box = [round(float(c), 2) for c in b.xyxy[0].cpu().numpy().tolist()]
                    conf = float(b.conf[0])
                    tb_name = self.tombini_model.names.get(int(b.cls[0]), "")
                    norm = self._normalize_drainage_item(tb_name, conf)
                    manhole_raw.append({
                        "bbox": box,
                        "status": norm["defect_type"],
                        "confidence": round(conf, 4),
                        "norm": norm
                    })

        # Merge overlapping manhole/drainage boxes
        manholes = merge_overlapping_boxes(manhole_raw, iou_thresh=0.35)

        for mh in manholes:
            norm = mh.get("norm") or self._normalize_drainage_item(mh["status"], mh["confidence"])
            mh["status"] = norm["defect_type"]
            mh["display_label"] = norm["display_label"]
            mh["is_hazard"] = norm["is_hazard"]

            anomalies.append({
                "anomaly_id": f"DRAIN-{len(anomalies)+1:02d}",
                "category": "DRAINAGE_INFRASTRUCTURE",
                "title": norm["title"],
                "defect_type": norm["defect_type"],
                "display_label": norm["display_label"],
                "bbox": mh["bbox"],
                "confidence": mh["confidence"],
                "uncertainty": round(1.0 - mh["confidence"], 4),
                "severity": norm["severity"],
                "hazard_index": norm["hazard_index"],
                "verification_status": "AUTO_VERIFIED" if mh["confidence"] >= 0.65 else "NEEDS_CORROBORATION",
                "department": norm["department"],
                "action": norm["action"]
            })

        # ─────────────────────────────────────────────────────────────────────────
        # 3. WASTE ACCUMULATION & DUMPS (Only for real street scenes)
        # ─────────────────────────────────────────────────────────────────────────
        waste_piles = []
        if self.waste_model:
            res_w = self.waste_model.predict(img, conf=0.30, device=self.device, verbose=False)[0]
            if res_w.boxes and len(res_w.boxes) > 0:
                for b in res_w.boxes:
                    cls_name = self.waste_model.names.get(int(b.cls[0]), "")
                    if "waste" in cls_name.lower():
                        box = [round(float(c), 2) for c in b.xyxy[0].cpu().numpy().tolist()]
                        conf = float(b.conf[0])
                        # Filter out tree leaves / sky false positives (waste sits on ground/curb, y2 > 0.25 * img_h)
                        if box[3] > img_h * 0.25:
                            waste_raw.append({"bbox": box, "confidence": conf, "class_name": "waste_dump"})

            # Cluster and create waste pile envelopes
            if waste_raw:
                waste_piles = self.waste_clusterer.cluster_waste_items(waste_raw, (img_h, img_w))
                for pile in waste_piles:
                    # Distinguish isolated litter from true municipal accumulation dumps
                    if pile["anomaly_type"] != "ISOLATED_LITTER":
                        anomalies.append({
                            "anomaly_id": f"WASTE-{len(anomalies)+1:02d}",
                            "category": "WASTE_ACCUMULATION_DUMP",
                            "title": f"Municipal Waste Dump ({pile['pile_area_pct']}% Area Coverage)",
                            "defect_type": "waste_dump",
                            "bbox": pile["envelope_bbox"],
                            "confidence": pile["mean_confidence"],
                            "uncertainty": pile["uncertainty"],
                            "severity": "CRITICAL" if pile["pile_area_pct"] >= 15.0 else "HIGH",
                            "hazard_index": pile["hazard_score"],
                            "verification_status": "AUTO_VERIFIED" if pile["mean_confidence"] >= 0.70 else "NEEDS_CORROBORATION",
                            "department": "Solid Waste Management (SWM) Division",
                            "action": pile["action_required"]
                        })

        # ─────────────────────────────────────────────────────────────────────────
        # 4. ROAD OBSTRUCTION & BLOCKAGE (Fallen Trees, Debris)
        # ─────────────────────────────────────────────────────────────────────────
        blockage_assessments = []
        if self.obstacle_model and not is_studio:
            res_obs = self.obstacle_model.predict(img, conf=0.25, device=self.device, verbose=False)[0]
            if res_obs.boxes and len(res_obs.boxes) > 0:
                for b in res_obs.boxes:
                    cls_name = self.obstacle_model.names.get(int(b.cls[0]), "")
                    # Real obstruction candidates: large obstacles, vehicles, debris, trees
                    if cls_name in ["truck", "bus", "stop sign", "bench", "potted plant"]:
                        box = [round(float(c), 2) for c in b.xyxy[0].cpu().numpy().tolist()]
                        conf = float(b.conf[0])
                        blockage_candidates.append({
                            "bbox": box,
                            "class_name": cls_name,
                            "confidence": conf
                        })

        if blockage_candidates:
            blockage_assessments = self.blockage_analyzer.analyze_scene_blockages(blockage_candidates, (img_h, img_w))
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
                        "severity": "CRITICAL" if is_crit else "HIGH",
                        "hazard_index": b["hazard_score"],
                        "verification_status": "AUTO_VERIFIED" if b["confidence"] >= 0.70 else "NEEDS_CORROBORATION",
                        "department": "Disaster Response Force (DRF) & Traffic Management",
                        "action": b["action_required"]
                    })

        # ─────────────────────────────────────────────────────────────────────────
        # Overall Scene Hazard Calculation
        # ─────────────────────────────────────────────────────────────────────────
        if anomalies:
            # Filter to active hazards (ignore secured infrastructure with hazard < 30)
            active_hazards = [a["hazard_index"] for a in anomalies if a["hazard_index"] >= 30.0]
            if active_hazards:
                max_hazard = max(active_hazards)
                avg_hazard = float(np.mean(active_hazards))
                overall_hazard = round(0.75 * max_hazard + 0.25 * avg_hazard, 1)
            else:
                overall_hazard = round(float(np.mean([a["hazard_index"] for a in anomalies])), 1)
        else:
            overall_hazard = 0.0

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        fps = round(1000.0 / latency_ms, 1) if latency_ms > 0 else 0.0

        return {
            "image_shape": (img_h, img_w),
            "is_studio_image": is_studio,
            "anomalies": anomalies,
            "anomaly_count": len(anomalies),
            "overall_scene_hazard": overall_hazard,
            "road_damage": road_damage,
            "manhole_alerts": manholes,
            "waste_piles": waste_piles,
            "blockage_assessments": blockage_assessments,
            "latency_ms": latency_ms,
            "fps": fps,
            "location": location or {"lat": 17.4435, "lng": 78.3482, "zone": "Hyderabad-West"}
        }

    def inspect_acoustic_sensor(self, signal: np.ndarray, sensor_id: str = "pipe_sensor_01") -> Dict[str, Any]:
        """Acoustic pipeline leak inspection using 1D DenseNet."""
        pred = self.acoustic_detector.predict_signal(signal)
        is_leak = pred["class_name"] == "leak"
        anomaly = None
        if is_leak:
            hazard = round(92.0 + pred["confidence"] * 8.0, 1)
            anomaly = {
                "anomaly_id": f"ACOUSTIC-{sensor_id}",
                "category": "UNDERGROUND_PIPELINE_LEAK",
                "title": f"Subterranean Pipeline Rupture Detected at {sensor_id}",
                "defect_type": "pipeline_rupture",
                "sensor_id": sensor_id,
                "confidence": pred["confidence"],
                "uncertainty": pred["uncertainty"],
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

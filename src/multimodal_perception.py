"""
Urban Sentinel - Unified Multimodal Perception Engine
Harmonizes Visual (RGB), Thermal (LWIR), and Acoustic (IoT) sensing
into a single anomaly detection framework with standardized incident reports.

This module is the integration point between Objective 1 (Detection) and
Objective 2 (Verification Before Action). It produces structured
CandidateIncident records with uncertainty scores that determine whether
a detection is auto-verified or requires active evidence acquisition.

Verification Thresholds:
    Confidence ≥ 0.75  →  AUTO-VERIFIED (immediate municipal ticket)
    0.35 ≤ Conf < 0.75 →  NEEDS VERIFICATION (trigger multi-modal corroboration)
    Confidence < 0.35  →  SUPPRESSED (too uncertain, log for analytics only)
"""

import time
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, asdict

import numpy as np
import cv2
import torch


@dataclass
class CandidateIncident:
    """Standardized incident record from multimodal perception."""
    incident_id: str
    timestamp: str
    modality: str           # "visual_rgb", "thermal", "rgb+thermal", "acoustic_iot"
    defect_type: str        # e.g. "pothole", "waste_pile", "leak", "open_manhole"
    defect_category: str    # "surface_road", "drainage", "waste", "pipeline"
    confidence: float
    uncertainty: float
    verification_status: str  # "auto_verified", "needs_verification", "suppressed"
    severity: str           # "critical", "high", "medium", "low"
    bbox: Optional[List[float]]      # Bounding box for visual detections [x1,y1,x2,y2]
    location: Optional[Dict]         # GPS or grid coordinates (if available)
    sensor_metadata: Dict
    corroborated: bool


# ─────────────────── Severity Classification ───────────────────────────

SEVERITY_MAP = {
    # Visual anomalies
    "pothole":        "high",
    "Pothole":        "high",
    "open_manhole":   "critical",
    "uncovered":      "critical",
    "broke":          "high",
    "lose":           "medium",
    "waste_pile":     "medium",
    "alligator crack": "medium",
    "transverse crack": "low",
    "longitudinal crack": "low",
    "other corruption": "low",
    # Acoustic
    "leak":           "critical",
    "normal_flow":    "low",
}


def classify_severity(defect_type: str, confidence: float) -> str:
    """Determine severity based on defect type and detection confidence."""
    base = SEVERITY_MAP.get(defect_type, "medium")
    # Upgrade severity if very high confidence
    if confidence >= 0.90 and base in ("medium", "high"):
        levels = ["low", "medium", "high", "critical"]
        idx = min(levels.index(base) + 1, 3)
        return levels[idx]
    return base


def classify_verification(confidence: float) -> str:
    """Determine verification status based on confidence threshold."""
    if confidence >= 0.75:
        return "auto_verified"
    elif confidence >= 0.35:
        return "needs_verification"
    else:
        return "suppressed"


def categorize_defect(defect_type: str) -> str:
    """Map defect type to infrastructure category."""
    dt = defect_type.lower()
    if any(k in dt for k in ["pothole", "crack", "corruption", "road"]):
        return "surface_road"
    elif any(k in dt for k in ["manhole", "uncovered", "broke", "lose", "circle", "good"]):
        return "drainage"
    elif any(k in dt for k in ["waste", "garbage"]):
        return "waste"
    elif any(k in dt for k in ["leak", "flow", "pipe"]):
        return "pipeline"
    return "other"


# ─────────────────── Multimodal Perception Engine ──────────────────────

class MultimodalPerceptionEngine:
    """
    Unified perception engine that ingests visual, thermal, and acoustic
    sensor data and produces standardized CandidateIncident records.

    Architecture:
        ┌─────────────────────┐
        │  RGB Camera Feed    │──→ YOLOv8 Detector ──┐
        └─────────────────────┘                       │
        ┌─────────────────────┐                       ├──→ Decision Fusion ──→ CandidateIncident[]
        │  Thermal (LWIR)     │──→ YOLOv8 Detector ──┘         │
        └─────────────────────┘                                 │
        ┌─────────────────────┐                                 │
        │  Acoustic IoT       │──→ 1D DenseNet ────────────────→┘
        │  (Vibration Sensor) │
        └─────────────────────┘

    Each incident record includes:
        - Unique ID, timestamp
        - Modality source(s)
        - Defect type and category
        - Confidence and uncertainty scores
        - Verification status (auto/needs/suppressed)
        - Severity classification
    """

    def __init__(
        self,
        models_dir: Union[str, Path] = None,
        device: str = None,
        enable_thermal: bool = True,
        enable_acoustic: bool = True
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.models_dir = Path(models_dir) if models_dir else Path(__file__).resolve().parent.parent / "models"
        self.enable_thermal = enable_thermal
        self.enable_acoustic = enable_acoustic

        # Visual detectors (lazy-loaded)
        self._visual_detectors = {}
        self._thermal_detector = None
        self._acoustic_detector = None

        # Model registry
        self.model_registry = {
            "garbage":  ("civic_anomalies_yolov8.pt",  "Garbage & Waste Accumulation"),
            "manhole":  ("manhole_detector_yolov8.pt", "Open & Damaged Manholes"),
            "rdd":      ("rdd2022_yolov8.pt",          "Road Cracks (RDD2022)"),
            "pothole":  ("pothole_yolov8.pt",          "Pothole Detection"),
        }

    def _get_visual_detector(self, category: str):
        """Lazy-load a visual YOLO detector."""
        if category not in self._visual_detectors:
            from src.detector import UrbanAnomalyDetector
            model_file, desc = self.model_registry[category]
            model_path = self.models_dir / model_file
            if model_path.exists():
                self._visual_detectors[category] = UrbanAnomalyDetector(
                    model_path=model_path, device=self.device, conf_threshold=0.20
                )
            else:
                print(f"  [!] Model not found: {model_path}")
                return None
        return self._visual_detectors[category]

    def _get_thermal_detector(self):
        """Lazy-load the thermal fusion detector."""
        if self._thermal_detector is None and self.enable_thermal:
            from src.thermal_fusion import ThermalFusionDetector
            model_path = self.models_dir / "civic_anomalies_yolov8.pt"
            if model_path.exists():
                self._thermal_detector = ThermalFusionDetector(
                    model_path=model_path, device=self.device, conf_threshold=0.20
                )
        return self._thermal_detector

    def _get_acoustic_detector(self):
        """Lazy-load the acoustic leak detector."""
        if self._acoustic_detector is None and self.enable_acoustic:
            from src.acoustic_detector import AcousticLeakDetector
            self._acoustic_detector = AcousticLeakDetector(device=self.device)
            # Check for pretrained weights
            weights_path = self.models_dir / "acoustic_leak_densenet1d.pt"
            if weights_path.exists():
                from src.acoustic_detector import DenseNet1D
                model = DenseNet1D(in_channels=1, num_classes=2).to(self.device)
                model.load_state_dict(torch.load(str(weights_path), map_location=self.device, weights_only=True))
                self._acoustic_detector.model = model
                print(f"[MultimodalEngine] Loaded acoustic model from {weights_path}")
            else:
                print(f"[MultimodalEngine] Acoustic model weights not found. Training fresh model...")
                self._acoustic_detector.train_and_evaluate(n_samples=3000, epochs=30)
        return self._acoustic_detector

    def process_visual_frame(
        self,
        image: Union[np.ndarray, str, Path],
        categories: List[str] = None,
        use_thermal_fusion: bool = True,
        location: Dict = None
    ) -> List[CandidateIncident]:
        """
        Process a visual frame through all applicable detectors.

        Args:
            image: BGR image or path
            categories: Which detectors to run ["garbage", "manhole", "rdd", "pothole"]
                        Default: all
            use_thermal_fusion: Whether to also run thermal fusion
            location: Optional GPS/grid coordinates

        Returns:
            List of CandidateIncident records
        """
        if categories is None:
            categories = list(self.model_registry.keys())

        timestamp = datetime.now().isoformat()
        incidents = []

        # Run each visual detector
        for cat in categories:
            detector = self._get_visual_detector(cat)
            if detector is None:
                continue

            result = detector.predict(image)

            for det in result["detections"]:
                incident = CandidateIncident(
                    incident_id=str(uuid.uuid4())[:12],
                    timestamp=timestamp,
                    modality="visual_rgb",
                    defect_type=det["class_name"],
                    defect_category=categorize_defect(det["class_name"]),
                    confidence=det["confidence"],
                    uncertainty=det["uncertainty"],
                    verification_status=classify_verification(det["confidence"]),
                    severity=classify_severity(det["class_name"], det["confidence"]),
                    bbox=det["bbox"],
                    location=location,
                    sensor_metadata={
                        "model": self.model_registry[cat][0],
                        "latency_ms": result["latency_ms"],
                        "device": result["device"]
                    },
                    corroborated=False
                )
                incidents.append(incident)

        # Thermal fusion pass (if enabled)
        if use_thermal_fusion and self.enable_thermal:
            thermal_det = self._get_thermal_detector()
            if thermal_det is not None:
                fusion_result = thermal_det.detect_fused(image)
                for det in fusion_result["fused_detections"]:
                    if det.get("corroborated", False):
                        incident = CandidateIncident(
                            incident_id=str(uuid.uuid4())[:12],
                            timestamp=timestamp,
                            modality=det.get("modality", "rgb+thermal"),
                            defect_type=det["class_name"],
                            defect_category=categorize_defect(det["class_name"]),
                            confidence=det["confidence"],
                            uncertainty=det["uncertainty"],
                            verification_status=classify_verification(det["confidence"]),
                            severity=classify_severity(det["class_name"], det["confidence"]),
                            bbox=det["bbox"],
                            location=location,
                            sensor_metadata={
                                "model": "thermal_fusion",
                                "fusion_alpha": fusion_result["fusion_alpha"],
                                "scene_mode": fusion_result["scene_mode"],
                                "latency_ms": fusion_result["latency_ms"]["total"]
                            },
                            corroborated=True
                        )
                        incidents.append(incident)

        return incidents

    def process_acoustic_signal(
        self,
        signal: np.ndarray,
        sensor_id: str = "pipe_sensor_01",
        location: Dict = None
    ) -> List[CandidateIncident]:
        """
        Process an acoustic vibration signal through the 1D DenseNet.

        Args:
            signal: 1D numpy array of acoustic/vibration samples
            sensor_id: Identifier for the IoT sensor
            location: Optional GPS/grid coordinates

        Returns:
            List of CandidateIncident records (0 or 1 incident)
        """
        acoustic_det = self._get_acoustic_detector()
        if acoustic_det is None or acoustic_det.model is None:
            return []

        result = acoustic_det.predict_signal(signal)
        timestamp = datetime.now().isoformat()

        incidents = []
        if result["class_name"] == "leak":
            incident = CandidateIncident(
                incident_id=str(uuid.uuid4())[:12],
                timestamp=timestamp,
                modality="acoustic_iot",
                defect_type="pipeline_leak",
                defect_category="pipeline",
                confidence=result["confidence"],
                uncertainty=result["uncertainty"],
                verification_status=classify_verification(result["confidence"]),
                severity=classify_severity("leak", result["confidence"]),
                bbox=None,
                location=location,
                sensor_metadata={
                    "sensor_id": sensor_id,
                    "model": "acoustic_leak_densenet1d",
                    "leak_probability": result["leak_probability"],
                    "latency_ms": result["latency_ms"],
                    "signal_length": len(signal)
                },
                corroborated=False
            )
            incidents.append(incident)

        return incidents

    def generate_incident_report(self, incidents: List[CandidateIncident]) -> Dict[str, Any]:
        """
        Generate a structured summary report from a batch of candidate incidents.
        """
        if not incidents:
            return {"total_incidents": 0, "summary": "No anomalies detected."}

        report = {
            "total_incidents": len(incidents),
            "by_verification_status": {},
            "by_modality": {},
            "by_category": {},
            "by_severity": {},
            "auto_verified_count": 0,
            "needs_verification_count": 0,
            "suppressed_count": 0,
            "corroborated_count": 0,
            "incidents": [asdict(inc) for inc in incidents]
        }

        for inc in incidents:
            # By status
            report["by_verification_status"][inc.verification_status] = \
                report["by_verification_status"].get(inc.verification_status, 0) + 1
            # By modality
            report["by_modality"][inc.modality] = \
                report["by_modality"].get(inc.modality, 0) + 1
            # By category
            report["by_category"][inc.defect_category] = \
                report["by_category"].get(inc.defect_category, 0) + 1
            # By severity
            report["by_severity"][inc.severity] = \
                report["by_severity"].get(inc.severity, 0) + 1

            if inc.verification_status == "auto_verified":
                report["auto_verified_count"] += 1
            elif inc.verification_status == "needs_verification":
                report["needs_verification_count"] += 1
            else:
                report["suppressed_count"] += 1

            if inc.corroborated:
                report["corroborated_count"] += 1

        return report

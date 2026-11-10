"""
Urban Sentinel - RGB-Thermal Multimodal Fusion Detection Engine
Dual-stream architecture for enhanced urban anomaly detection under
varying illumination conditions (day, night, glare, rain).

Architecture:
    RGB Branch:     YOLOv8 feature extractor → RGB detection set
    Thermal Branch: Simulated thermal channel → YOLOv8 → Thermal detection set
    Fusion Head:    Weighted NMS + confidence recalibration on merged detections

Fusion strategies:
    - Decision-Level Fusion: Independent RGB + Thermal detections merged via NMS
    - Confidence Recalibration: Fused confidence = α·conf_rgb + (1-α)·conf_thermal
    - Day/Night Adaptive Weighting: α varies with estimated scene illumination
"""

import time
import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Union

import cv2
import torch
from ultralytics import YOLO


# ─────────────────────── Thermal Image Simulation ───────────────────────

def simulate_thermal_image(rgb_image: np.ndarray, mode: str = "day") -> np.ndarray:
    """
    Simulates a thermal (LWIR 8-14μm) image from an RGB frame.
    
    Real thermal cameras capture heat emission. We approximate this by:
      1. Converting to grayscale (luminance proxy for reflectance)
      2. Inverting contrast (hot objects = bright in thermal)
      3. Applying Gaussian smoothing (thermal diffusion effect)
      4. Adding sensor noise characteristic of uncooled microbolometers
      5. For night mode: reduce overall contrast, amplify heat signatures
    
    Args:
        rgb_image: BGR image (H, W, 3)
        mode: "day" or "night" — affects thermal contrast and noise model
    
    Returns:
        Simulated thermal image as 3-channel BGR (for YOLO compatibility)
    """
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Invert: hot surfaces (road, concrete, metal) appear bright in thermal
    thermal = 255.0 - gray

    # Apply thermal diffusion blur (real thermal has lower spatial resolution)
    thermal = cv2.GaussianBlur(thermal, (5, 5), 1.5)

    if mode == "night":
        # Night: amplify thermal contrast, reduce ambient background
        thermal = np.clip((thermal - 100) * 1.8 + 128, 0, 255)
        # Higher sensor noise in night mode (lower SNR)
        noise = np.random.normal(0, 8, thermal.shape).astype(np.float32)
    else:
        # Day: moderate thermal contrast
        thermal = np.clip((thermal - 80) * 1.3 + 100, 0, 255)
        noise = np.random.normal(0, 3, thermal.shape).astype(np.float32)

    thermal = np.clip(thermal + noise, 0, 255).astype(np.uint8)

    # Apply COLORMAP_JET for thermal visualization (also makes it 3-channel for YOLO)
    thermal_color = cv2.applyColorMap(thermal, cv2.COLORMAP_JET)
    return thermal_color


def estimate_scene_illumination(rgb_image: np.ndarray) -> float:
    """
    Estimates scene illumination level from an RGB image.
    Returns value in [0, 1] where 0 = very dark (night), 1 = bright (day).
    """
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2GRAY)
    mean_brightness = gray.mean() / 255.0
    return float(np.clip(mean_brightness, 0.0, 1.0))


# ────────────────────── Fusion Detection Engine ─────────────────────────

class ThermalFusionDetector:
    """
    Dual-stream RGB + Thermal detection with decision-level fusion.

    The system runs the same YOLO model independently on:
      1. Original RGB image (visual features: color, texture, edges)
      2. Simulated thermal image (heat emission patterns)

    Then fuses detections using adaptive weighted NMS:
      - In well-lit scenes (day), RGB weight α ≈ 0.7
      - In dark scenes (night), thermal weight (1-α) dominates
      - Matched detections get recalibrated confidence boost
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        device: str = None,
        conf_threshold: float = 0.15,
        fusion_iou_threshold: float = 0.45
    ):
        self.model_path = Path(model_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.conf_threshold = conf_threshold
        self.fusion_iou_threshold = fusion_iou_threshold

        print(f"[ThermalFusionDetector] Loading {self.model_path.name} on {self.device}...")
        self.model = YOLO(str(self.model_path)).to(self.device)
        self.class_names = self.model.names

        # GPU warmup
        if "cuda" in self.device:
            dummy = torch.zeros((1, 3, 640, 640), device=self.device)
            _ = self.model(dummy, verbose=False)

        print(f"[ThermalFusionDetector] Ready. Classes: {list(self.class_names.values())}")

    def _run_detector(self, image: np.ndarray, conf: float = None) -> List[Dict[str, Any]]:
        """Run YOLO inference on a single image and return detections."""
        conf = conf or self.conf_threshold
        results = self.model.predict(source=image, conf=conf, device=self.device, verbose=False)
        res = results[0]
        detections = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for i in range(len(xyxy)):
                detections.append({
                    "bbox": [round(c, 2) for c in xyxy[i].tolist()],
                    "confidence": round(float(confs[i]), 4),
                    "class_id": int(clss[i]),
                    "class_name": self.class_names.get(int(clss[i]), str(clss[i])),
                    "uncertainty": round(1.0 - float(confs[i]), 4)
                })
        return detections

    @staticmethod
    def _box_iou(box1: List[float], box2: List[float]) -> float:
        """Compute IoU between two boxes [x1, y1, x2, y2]."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
        area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
        union = area1 + area2 - inter
        return inter / (union + 1e-16)

    def detect_fused(
        self,
        image: Union[np.ndarray, str, Path],
        scene_mode: str = "auto"
    ) -> Dict[str, Any]:
        """
        Run dual-stream RGB + Thermal fusion detection.

        Args:
            image: BGR image or path
            scene_mode: "day", "night", or "auto" (estimates from image brightness)

        Returns:
            {
                "rgb_detections": [...],
                "thermal_detections": [...],
                "fused_detections": [...],
                "illumination": float,
                "fusion_alpha": float,
                "latency_ms": {...}
            }
        """
        if isinstance(image, (str, Path)):
            rgb_img = cv2.imread(str(image))
            if rgb_img is None:
                raise ValueError(f"Cannot load image from {image}")
        else:
            rgb_img = image.copy()

        # Estimate illumination
        illumination = estimate_scene_illumination(rgb_img)
        if scene_mode == "auto":
            actual_mode = "day" if illumination > 0.35 else "night"
        else:
            actual_mode = scene_mode

        # Adaptive fusion weight: higher α = more weight on RGB
        if actual_mode == "day":
            alpha = 0.65 + 0.15 * illumination  # 0.65–0.80 for day
        else:
            alpha = 0.20 + 0.20 * illumination  # 0.20–0.40 for night

        # RGB stream
        t0 = time.perf_counter()
        rgb_dets = self._run_detector(rgb_img)
        t_rgb = (time.perf_counter() - t0) * 1000

        # Thermal stream
        thermal_img = simulate_thermal_image(rgb_img, mode=actual_mode)
        t0 = time.perf_counter()
        thermal_dets = self._run_detector(thermal_img)
        t_thermal = (time.perf_counter() - t0) * 1000

        # Decision-level fusion
        t0 = time.perf_counter()
        fused_dets = self._fuse_detections(rgb_dets, thermal_dets, alpha)
        t_fusion = (time.perf_counter() - t0) * 1000

        return {
            "rgb_detections": rgb_dets,
            "thermal_detections": thermal_dets,
            "fused_detections": fused_dets,
            "illumination": round(illumination, 4),
            "scene_mode": actual_mode,
            "fusion_alpha": round(alpha, 4),
            "latency_ms": {
                "rgb": round(t_rgb, 2),
                "thermal": round(t_thermal, 2),
                "fusion": round(t_fusion, 3),
                "total": round(t_rgb + t_thermal + t_fusion, 2)
            },
            "thermal_image": thermal_img,
            "counts": {
                "rgb_only": len(rgb_dets),
                "thermal_only": len(thermal_dets),
                "fused": len(fused_dets)
            }
        }

    def _fuse_detections(
        self,
        rgb_dets: List[Dict],
        thermal_dets: List[Dict],
        alpha: float
    ) -> List[Dict]:
        """
        Decision-level fusion with adaptive confidence recalibration.

        For each RGB detection, find the best-matching thermal detection (by IoU).
        - If matched (IoU ≥ threshold): recalibrate confidence = α·rgb + (1-α)·thermal
          and mark as "corroborated" (multi-modal agreement)
        - If unmatched RGB detection: keep with slight confidence penalty
        - If unmatched thermal detection: add with thermal-only confidence

        Corroborated detections receive a confidence boost (multi-modal agreement 
        indicates higher reliability), implementing the verification-before-action 
        philosophy of Urban Sentinel.
        """
        fused = []
        used_thermal = set()

        # Match RGB → Thermal
        for rd in rgb_dets:
            best_iou = 0.0
            best_td_idx = -1
            for ti, td in enumerate(thermal_dets):
                if ti in used_thermal:
                    continue
                iou = self._box_iou(rd["bbox"], td["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_td_idx = ti

            if best_iou >= self.fusion_iou_threshold and best_td_idx >= 0:
                # Corroborated detection
                td = thermal_dets[best_td_idx]
                used_thermal.add(best_td_idx)
                fused_conf = alpha * rd["confidence"] + (1 - alpha) * td["confidence"]
                # Multi-modal agreement boost (capped at 0.98)
                corroboration_boost = min(0.08, best_iou * 0.1)
                fused_conf = min(0.98, fused_conf + corroboration_boost)

                fused.append({
                    "bbox": rd["bbox"],
                    "confidence": round(fused_conf, 4),
                    "uncertainty": round(1.0 - fused_conf, 4),
                    "class_id": rd["class_id"],
                    "class_name": rd["class_name"],
                    "modality": "rgb+thermal",
                    "corroborated": True,
                    "iou_agreement": round(best_iou, 4)
                })
            else:
                # RGB-only detection (no thermal corroboration)
                fused.append({
                    "bbox": rd["bbox"],
                    "confidence": round(rd["confidence"] * 0.95, 4),  # slight penalty
                    "uncertainty": round(1.0 - rd["confidence"] * 0.95, 4),
                    "class_id": rd["class_id"],
                    "class_name": rd["class_name"],
                    "modality": "rgb_only",
                    "corroborated": False
                })

        # Thermal-only detections (not matched to any RGB)
        for ti, td in enumerate(thermal_dets):
            if ti not in used_thermal:
                fused.append({
                    "bbox": td["bbox"],
                    "confidence": round(td["confidence"] * 0.85, 4),  # thermal-only penalty
                    "uncertainty": round(1.0 - td["confidence"] * 0.85, 4),
                    "class_id": td["class_id"],
                    "class_name": td["class_name"],
                    "modality": "thermal_only",
                    "corroborated": False
                })

        # Sort by confidence descending
        fused.sort(key=lambda d: d["confidence"], reverse=True)
        return fused


def evaluate_fusion_comparison(
    model_path: Union[str, Path],
    image_dir: Union[str, Path],
    output_dir: Union[str, Path] = None,
    max_images: int = 60,
    ground_truths: List[List[Dict]] = None
) -> Dict[str, Any]:
    """
    Run a comparative evaluation of RGB-only vs Thermal-only vs RGB+Thermal Fused
    detection across a set of test images.

    Returns metrics for all three modes to demonstrate fusion gain.
    """
    from src.metrics import evaluate_detections

    image_dir = Path(image_dir)
    img_files = sorted(list(image_dir.glob("*.jpg")))[:max_images]
    if not img_files:
        print(f"  [!] No images found in {image_dir}")
        return {}

    detector = ThermalFusionDetector(model_path=model_path, conf_threshold=0.20)

    rgb_all_preds = []
    thermal_all_preds = []
    fused_all_preds = []
    latencies_rgb = []
    latencies_thermal = []
    latencies_fused = []
    corroboration_rates = []

    out_dir = Path(output_dir) if output_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    for idx, img_p in enumerate(img_files):
        result = detector.detect_fused(img_p, scene_mode="auto")

        rgb_all_preds.append(result["rgb_detections"])
        thermal_all_preds.append(result["thermal_detections"])
        fused_all_preds.append(result["fused_detections"])

        latencies_rgb.append(result["latency_ms"]["rgb"])
        latencies_thermal.append(result["latency_ms"]["thermal"])
        latencies_fused.append(result["latency_ms"]["total"])

        n_fused = len(result["fused_detections"])
        n_corr = sum(1 for d in result["fused_detections"] if d.get("corroborated", False))
        if n_fused > 0:
            corroboration_rates.append(n_corr / n_fused)

        # Save thermal visualization for first few images
        if out_dir and idx < 10 and result.get("thermal_image") is not None:
            cv2.imwrite(str(out_dir / f"thermal_{img_p.name}"), result["thermal_image"])

    # Compute metrics for each mode
    comparison = {}
    if ground_truths is not None and len(ground_truths) == len(img_files):
        for mode_name, preds_list in [("RGB_Only", rgb_all_preds), ("Thermal_Only", thermal_all_preds), ("RGB_Thermal_Fused", fused_all_preds)]:
            m = evaluate_detections(ground_truths, preds_list)
            comparison[mode_name] = m
    
    # Latency comparison
    comparison["latency"] = {
        "rgb_avg_ms": round(float(np.mean(latencies_rgb)), 2),
        "thermal_avg_ms": round(float(np.mean(latencies_thermal)), 2),
        "fused_total_avg_ms": round(float(np.mean(latencies_fused)), 2),
        "rgb_fps": round(1000.0 / float(np.mean(latencies_rgb)), 1) if np.mean(latencies_rgb) > 0 else 0,
        "fused_fps": round(1000.0 / float(np.mean(latencies_fused)), 1) if np.mean(latencies_fused) > 0 else 0,
    }

    # Detection count comparison
    comparison["detection_counts"] = {
        "rgb_total": sum(len(p) for p in rgb_all_preds),
        "thermal_total": sum(len(p) for p in thermal_all_preds),
        "fused_total": sum(len(p) for p in fused_all_preds),
        "avg_corroboration_rate": round(float(np.mean(corroboration_rates)) * 100, 1) if corroboration_rates else 0.0
    }

    comparison["images_evaluated"] = len(img_files)
    return comparison

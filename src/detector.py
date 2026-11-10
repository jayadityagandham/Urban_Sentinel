"""
Urban Sentinel - AI Detection Engine
Supports GPU-accelerated inference with uncertainty quantification.
"""

import time
from pathlib import Path
from typing import List, Dict, Any, Union
import cv2
import numpy as np
import torch
from ultralytics import YOLO

class UrbanAnomalyDetector:
    def __init__(self, model_path: Union[str, Path], device: str = None, conf_threshold: float = 0.25):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found at {self.model_path}")

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.conf_threshold = conf_threshold
        print(f"[UrbanAnomalyDetector] Loading {self.model_path.name} on {self.device}...")
        self.model = YOLO(str(self.model_path)).to(self.device)
        self.class_names = self.model.names

        # Warmup GPU
        if "cuda" in self.device:
            dummy = torch.zeros((1, 3, 640, 640), device=self.device)
            _ = self.model(dummy, verbose=False)
        print(f"[UrbanAnomalyDetector] Ready. Target classes: {list(self.class_names.values())}")

    def predict(
        self,
        image: Union[np.ndarray, str, Path],
        conf: float = None,
        iou: float = 0.45
    ) -> Dict[str, Any]:
        """
        Runs detection on an image.
        Returns:
            {
                "detections": list of dicts,
                "latency_ms": float,
                "fps": float,
                "image_shape": (h, w)
            }
        """
        if conf is None:
            conf = self.conf_threshold

        t0 = time.perf_counter()
        results = self.model.predict(
            source=image,
            conf=conf,
            iou=iou,
            device=self.device,
            verbose=False
        )
        t1 = time.perf_counter()

        latency_ms = (t1 - t0) * 1000.0
        fps = 1000.0 / latency_ms if latency_ms > 0 else 0.0

        detections = []
        res = results[0]
        boxes = res.boxes

        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)

            for i in range(len(xyxy)):
                box = xyxy[i].tolist()
                c = float(confs[i])
                cls_id = int(clss[i])
                cls_name = self.class_names.get(cls_id, str(cls_id))

                # Standard epistemic uncertainty proxy: 1 - confidence
                # (For multi-class, entropy = -sum(p * log p))
                uncertainty = round(1.0 - c, 4)

                detections.append({
                    "bbox": [round(coord, 2) for coord in box],
                    "confidence": round(c, 4),
                    "uncertainty": uncertainty,
                    "class_id": cls_id,
                    "class_name": cls_name
                })

        h, w = res.orig_shape if hasattr(res, "orig_shape") else (0, 0)

        return {
            "detections": detections,
            "latency_ms": round(latency_ms, 2),
            "fps": round(fps, 1),
            "image_shape": (h, w),
            "device": self.device
        }

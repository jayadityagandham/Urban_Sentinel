"""
Urban Sentinel - Vision-Language Civic Anomaly Perception Engine (VLM)
Leverages state-of-the-art multimodal Foundation Models on NVIDIA RTX 4080:
1. BLIP (Bootstrapping Language-Image Pre-training): Natural-Language Scene Transcription & Captioning
2. OWLv2 (Open-Vocabulary Vision-Language Detection): Grounded text-conditioned spatial localization
3. Uncertainty-Aware Civic Risk Scoring: Translates vision-language embeddings into municipal hazard indices (0-100)
4. Automated Department Routing & Verification

Solves the limitations of small, noisy YOLO bounding boxes by replacing them with
deep Vision Transformer (ViT) open-vocabulary grounding and zero-shot reasoning.
"""

import time
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Union
import numpy as np
import cv2
from PIL import Image
import torch
from transformers import (
    Owlv2Processor,
    Owlv2ForObjectDetection,
    BlipProcessor,
    BlipForConditionalGeneration
)

from src.road_blockage_analyzer import RoadBlockageAnalyzer


# Standardized open-vocabulary grounding concepts mapped to municipal infrastructure
MUNICIPAL_GROUNDING_CONCEPTS = [
    {
        "phrase": "a road pothole crater",
        "defect_type": "pothole",
        "display_name": "Pothole Crater",
        "category": "ROAD_SURFACE_FAILURE",
        "severity": "HIGH",
        "base_hazard": 78.0,
        "hazard_multiplier": 20.0,
        "department": "GHMC / PWD Road Maintenance Division",
        "action": "Dispatch asphalt patching crew to repair road crater."
    },
    {
        "phrase": "a storm drain grate in the road gutter",
        "defect_type": "storm_drain_grate",
        "display_name": "Storm Drain Grate (Intact)",
        "category": "DRAINAGE_INFRASTRUCTURE",
        "severity": "LOW",
        "base_hazard": 15.0,
        "hazard_multiplier": 5.0,
        "department": "Stormwater Drainage Maintenance",
        "action": "Drainage asset verified intact. Record in municipal GIS inventory."
    },
    {
        "phrase": "an open uncovered manhole hole",
        "defect_type": "open_manhole",
        "display_name": "Uncovered Manhole (Emergency)",
        "category": "DRAINAGE_INFRASTRUCTURE",
        "severity": "CRITICAL",
        "base_hazard": 92.0,
        "hazard_multiplier": 8.0,
        "department": "HMWSSB Sewerage & Drainage Board",
        "action": "EMERGENCY: Immediate safety barricading and cover replacement."
    },
    {
        "phrase": "a circular manhole cover",
        "defect_type": "manhole_cover_secured",
        "display_name": "Manhole Cover (Secured)",
        "category": "DRAINAGE_INFRASTRUCTURE",
        "severity": "LOW",
        "base_hazard": 10.0,
        "hazard_multiplier": 5.0,
        "department": "Municipal Assets & Sewerage",
        "action": "Manhole cover verified secured. Routine surveillance log."
    },
    {
        "phrase": "a pile of garbage or trash dump on the street",
        "defect_type": "waste_dump",
        "display_name": "Municipal Waste Dump",
        "category": "WASTE_ACCUMULATION_DUMP",
        "severity": "HIGH",
        "base_hazard": 75.0,
        "hazard_multiplier": 22.0,
        "department": "Solid Waste Management (SWM) Division",
        "action": "Dispatch SWM compactor truck for municipal waste clearance."
    },
    {
        "phrase": "a fallen tree trunk blocking the road",
        "defect_type": "fallen_tree_blockage",
        "display_name": "Fallen Tree Obstruction",
        "category": "ROAD_BLOCKAGE_HAZARD",
        "severity": "CRITICAL",
        "base_hazard": 85.0,
        "hazard_multiplier": 15.0,
        "department": "Disaster Response Force (DRF) & Emergency Traffic Management",
        "action": "Immediate emergency clearance: Road obstructed by fallen tree."
    },
    {
        "phrase": "concrete construction barriers or rubble blocking the road",
        "defect_type": "construction_barrier_blockage",
        "display_name": "Road Construction Barrier Obstruction",
        "category": "ROAD_BLOCKAGE_HAZARD",
        "severity": "CRITICAL",
        "base_hazard": 85.0,
        "hazard_multiplier": 15.0,
        "department": "Traffic Police & Municipal Infrastructure Division",
        "action": "CRITICAL: Roadway obstructed by construction barriers / debris. Divert traffic and clear lanes."
    },
    {
        "phrase": "water flooding or water leakage stream on the road",
        "defect_type": "surface_water_leakage",
        "display_name": "Surface Water Leakage / Ponding",
        "category": "WATER_INFRASTRUCTURE_RUPTURE",
        "severity": "HIGH",
        "base_hazard": 70.0,
        "hazard_multiplier": 22.0,
        "department": "HMWSSB Water Supply & Pipeline Maintenance",
        "action": "Active water leakage on road. Trigger subterranean acoustic sensor corroboration."
    }
]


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


def nms_boxes(boxes_list: List[Dict[str, Any]], iou_thresh: float = 0.35) -> List[Dict[str, Any]]:
    """Merges overlapping duplicate detections, keeping highest confidence."""
    if not boxes_list:
        return []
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


class VisionLanguageAnomalyEngine:
    """
    Vision-Language Model (VLM) for Grounded Infrastructure Anomaly Detection & Scene Transcription.
    Powered by OWLv2 (Open-Vocabulary Grounded ViT) and BLIP (Vision-Language Captioning).
    """
    def __init__(
        self,
        owl_model_id: str = "google/owlv2-base-patch16-ensemble",
        blip_model_id: str = "Salesforce/blip-image-captioning-base",
        device: str = None
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[VLMAnomalyEngine] Initializing Vision-Language Foundation Models on {self.device}...")

        # 1. BLIP Scene Transcriber
        self.blip_proc = BlipProcessor.from_pretrained(blip_model_id)
        self.blip_model = BlipForConditionalGeneration.from_pretrained(blip_model_id).to(self.device)

        # 2. OWLv2 Open-Vocabulary Grounded Detector
        self.owl_proc = Owlv2Processor.from_pretrained(owl_model_id)
        self.owl_model = Owlv2ForObjectDetection.from_pretrained(owl_model_id).to(self.device)

        # 3. Grounding Phrases
        self.concepts = MUNICIPAL_GROUNDING_CONCEPTS
        self.query_phrases = [c["phrase"] for c in self.concepts]

        # 4. Blockage Analyzer
        self.blockage_analyzer = RoadBlockageAnalyzer()

        # Warm-up pass on GPU
        if self.device == "cuda":
            dummy_img = Image.new("RGB", (320, 320), color=(128, 128, 128))
            in_b = self.blip_proc(dummy_img, return_tensors="pt").to(self.device)
            _ = self.blip_model.generate(**in_b, max_new_tokens=5)
            in_o = self.owl_proc(text=[["road"]], images=dummy_img, return_tensors="pt").to(self.device)
            with torch.no_grad():
                _ = self.owl_model(**in_o)

        print(f"[VLMAnomalyEngine] Ready. VLM Perception Acceleration Active on {self.device}.\n")

    def _is_studio_catalog_image(self, img_np: np.ndarray, transcription: str) -> bool:
        """Identifies catalog product shots on pure white backgrounds."""
        gray = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)
        white_ratio = float((gray > 225).mean())
        catalog_words = ["can", "tin", "white background", "isolated", "bucket", "can of"]
        is_catalog_word = any(w in transcription.lower() for w in catalog_words)
        return white_ratio > 0.32 or (white_ratio > 0.25 and is_catalog_word)

    def transcribe_scene(self, pil_image: Image.Image) -> str:
        """Generates natural-language transcription of the infrastructure scene."""
        inputs = self.blip_proc(pil_image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output_tokens = self.blip_model.generate(**inputs, max_new_tokens=40)
        caption = self.blip_proc.decode(output_tokens[0], skip_special_tokens=True)
        return caption.strip().capitalize()

    def inspect_scene(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        detection_threshold: float = 0.20,
        location: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Runs comprehensive Vision-Language Anomaly Perception:
        - Natural language transcription
        - Open-vocabulary grounded bounding box detection
        - Uncertainty estimation (1.0 - VLM confidence)
        - Municipal Hazard Index calculation (0-100)
        - Actionable department routing
        """
        t0 = time.perf_counter()

        # Load image formats
        if isinstance(image, (str, Path)):
            pil_img = Image.open(str(image)).convert("RGB")
            cv_img = cv2.imread(str(image))
        elif isinstance(image, np.ndarray):
            cv_img = image.copy()
            pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        elif isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
            cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")

        w, h = pil_img.size

        # 1. Natural Language Transcription
        transcription = self.transcribe_scene(pil_img)

        # 2. Studio Catalog Check
        is_studio = self._is_studio_catalog_image(cv_img, transcription)
        if is_studio:
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "engine_type": "Vision-Language Model (VLM)",
                "image_shape": (h, w),
                "is_studio_image": True,
                "vlm_transcription": transcription,
                "scene_classification": "STUDIO_CATALOG_SPECIMEN",
                "overall_scene_hazard": 0.0,
                "hazard_status": "NO HAZARD DETECTED",
                "anomaly_count": 0,
                "anomalies": [],
                "road_damage": [],
                "manhole_alerts": [],
                "waste_piles": [],
                "blockage_assessments": [],
                "latency_ms": lat,
                "fps": round(1000.0 / lat, 1) if lat > 0 else 0.0,
                "location": location or {"lat": 17.4435, "lng": 78.3482, "zone": "Hyderabad-West"},
                "message": f"VLM Identified catalog product on studio background: '{transcription}'. Zero civic hazard."
            }

        # 3. Grounded Open-Vocabulary Detection
        inputs = self.owl_proc(text=[self.query_phrases], images=pil_img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.owl_model(**inputs)

        target_sizes = torch.tensor([[h, w]]).to(self.device)
        owl_results = self.owl_proc.post_process_grounded_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=detection_threshold
        )[0]

        raw_detections = []
        for box, score, label_idx in zip(owl_results["boxes"], owl_results["scores"], owl_results["labels"]):
            b = [round(float(c), 2) for c in box.tolist()]
            # Clamp to image boundaries
            b = [max(0.0, b[0]), max(0.0, b[1]), min(float(w), b[2]), min(float(h), b[3])]
            conf = float(score.item())
            matched_concept = self.concepts[label_idx]

            raw_detections.append({
                "bbox": b,
                "confidence": round(conf, 4),
                "uncertainty": round(1.0 - conf, 4),
                "concept": matched_concept
            })

        # 4. NMS Box Deduplication
        deduped = nms_boxes(raw_detections, iou_thresh=0.35)

        anomalies = []
        road_damage = []
        manhole_alerts = []
        waste_piles = []
        blockage_candidates = []
        water_leaks = []

        for d in deduped:
            c = d["concept"]
            box = d["bbox"]
            conf = d["confidence"]
            unc = d["uncertainty"]
            hazard = round(c["base_hazard"] + conf * c["hazard_multiplier"], 1)

            anomaly_record = {
                "anomaly_id": f"VLM-{len(anomalies)+1:02d}",
                "category": c["category"],
                "title": f"{c['display_name']} ({conf*100:.0f}%)",
                "defect_type": c["defect_type"],
                "display_label": f"{c['display_name'].upper()} {conf*100:.0f}%",
                "bbox": box,
                "confidence": conf,
                "uncertainty": unc,
                "severity": c["severity"],
                "hazard_index": hazard,
                "verification_status": "AUTO_VERIFIED" if conf >= 0.50 else "NEEDS_CORROBORATION",
                "department": c["department"],
                "action": c["action"]
            }
            anomalies.append(anomaly_record)

            if c["category"] == "ROAD_SURFACE_FAILURE":
                road_damage.append({
                    "bbox": box,
                    "defect_type": c["display_name"],
                    "confidence": conf,
                    "uncertainty": unc,
                    "source": "vlm_owlv2"
                })
            elif c["category"] == "DRAINAGE_INFRASTRUCTURE":
                is_hazard = c["severity"] in ["HIGH", "CRITICAL"]
                manhole_alerts.append({
                    "bbox": box,
                    "status": c["defect_type"],
                    "confidence": conf,
                    "display_label": f"{c['display_name'].upper()} {conf*100:.0f}%",
                    "is_hazard": is_hazard
                })
            elif c["category"] == "WASTE_ACCUMULATION_DUMP":
                # Compute area coverage %
                area_pct = round(((box[2] - box[0]) * (box[3] - box[1]) / float(w * h)) * 100.0, 2)
                waste_piles.append({
                    "pile_id": f"VLM-PILE-{len(waste_piles)+1:02d}",
                    "envelope_bbox": box,
                    "item_count": 1,
                    "pile_area_pct": area_pct,
                    "mean_confidence": conf,
                    "uncertainty": unc,
                    "anomaly_type": "SEVERE_MUNICIPAL_DUMP" if area_pct >= 12.0 else "MODERATE_WASTE_PILE",
                    "hazard_score": hazard,
                    "action_required": c["action"]
                })
            elif c["category"] == "ROAD_BLOCKAGE_HAZARD":
                blockage_candidates.append({
                    "bbox": box,
                    "object_label": c["display_name"],
                    "confidence": conf
                })
            elif c["category"] == "WATER_INFRASTRUCTURE_RUPTURE":
                water_leaks.append({
                    "leak_id": f"VLM-LEAK-{len(water_leaks)+1:02d}",
                    "bbox": box,
                    "defect_type": c["display_name"],
                    "confidence": conf,
                    "uncertainty": unc,
                    "hazard_score": hazard,
                    "action_required": c["action"]
                })

        # 5. Road Blockage Geometric Analysis
        blockage_assessments = []
        if blockage_candidates:
            blockage_assessments = self.blockage_analyzer.analyze_scene_blockages(blockage_candidates, (h, w))

        # 6. Overall Hazard Calculation
        if anomalies:
            active_hazards = [a["hazard_index"] for a in anomalies if a.get("hazard_index", 0) >= 30.0]
            if active_hazards:
                max_h = max(active_hazards)
                avg_h = float(np.mean(active_hazards))
                overall_hazard = round(0.75 * max_h + 0.25 * avg_h, 1)
            else:
                overall_hazard = round(float(np.mean([a["hazard_index"] for a in anomalies])), 1)
        else:
            overall_hazard = 0.0

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        fps = round(1000.0 / latency_ms, 1) if latency_ms > 0 else 0.0

        return {
            "engine_type": "Vision-Language Model (VLM)",
            "image_shape": (h, w),
            "is_studio_image": False,
            "vlm_transcription": transcription,
            "anomalies": anomalies,
            "anomaly_count": len(anomalies),
            "overall_scene_hazard": overall_hazard,
            "road_damage": road_damage,
            "manhole_alerts": manhole_alerts,
            "waste_piles": waste_piles,
            "blockage_assessments": blockage_assessments,
            "water_leaks": water_leaks,
            "latency_ms": latency_ms,
            "fps": fps,
            "location": location or {"lat": 17.4435, "lng": 78.3482, "zone": "Hyderabad-West"}
        }

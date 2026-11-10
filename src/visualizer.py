"""
Urban Sentinel - Visualizer Module
Draws high-contrast bounding boxes, labels, and confidence tags on detected urban infrastructure anomalies.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Union

# Distinct color palette (BGR) for urban infrastructure categories
PALETTE = {
    "pothole": (0, 0, 255),         # Red
    "crack": (0, 165, 255),          # Orange
    "garbage": (0, 255, 255),        # Yellow
    "waterlogging": (255, 128, 0),   # Sky blue
    "fallen_tree": (34, 139, 34),    # Forest green
    "open_manhole": (128, 0, 128),   # Purple
    "damaged_sign": (255, 0, 255),   # Magenta
    "default": (0, 255, 0)           # Bright Green
}

def get_color_for_label(label: str) -> tuple:
    norm_label = label.lower().replace(" ", "_").replace("-", "_")
    for key, color in PALETTE.items():
        if key in norm_label:
            return color
    return PALETTE["default"]

def draw_detections(
    image: Union[np.ndarray, str, Path],
    detections: List[Dict[str, Any]],
    output_path: Union[str, Path] = None,
    show_uncertainty: bool = True
) -> np.ndarray:
    """
    Renders bounding boxes and information badges onto the image.
    detections format:
    [
        {
            "bbox": [x1, y1, x2, y2],
            "class_name": "pothole",
            "confidence": 0.88,
            "uncertainty": 0.12 (optional)
        }, ...
    ]
    """
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image))
        if img is None:
            raise ValueError(f"Could not load image from {image}")
    else:
        img = image.copy()

    h, w = img.shape[:2]

    for det in detections:
        box = det["bbox"]
        x1, y1, x2, y2 = map(int, box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        cls_name = det.get("class_name", "anomaly")
        conf = det.get("confidence", 0.0)
        uncertainty = det.get("uncertainty", 1.0 - conf)
        color = get_color_for_label(cls_name)

        # Draw box with outline for visibility on bright/dark roads
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 3)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Build label text
        if show_uncertainty:
            text = f"{cls_name.upper()} {conf*100:.1f}% (Unc: {uncertainty*100:.1f}%)"
        else:
            text = f"{cls_name.upper()} {conf*100:.1f}%"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

        badge_y1 = max(0, y1 - th - baseline - 6)
        badge_y2 = y1
        badge_x2 = min(w, x1 + tw + 8)

        # Draw badge background
        cv2.rectangle(img, (x1, badge_y1), (badge_x2, badge_y2), color, -1)
        cv2.putText(
            img,
            text,
            (x1 + 4, badge_y2 - baseline - 2),
            font,
            font_scale,
            (0, 0, 0) if (color[0]*0.114 + color[1]*0.587 + color[2]*0.299) > 150 else (255, 255, 255),
            thickness,
            cv2.LINE_AA
        )

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_p), img)

    return img

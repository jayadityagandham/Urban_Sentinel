"""
Urban Sentinel - Road Blockage & Obstruction Analysis Engine
Quantifies whether detected obstacles (fallen trees, debris, piles, vehicles)
are actively blocking the drivable road or merely adjacent on the roadside.

Solves the Core Civic Challenge:
A fallen tree on a sidewalk is a low-urgency routine maintenance issue.
A fallen tree spanning across the drivable lane is a critical emergency blockage!

Methodology:
1. Models the Drivable Road Corridor (Perspective Trapezoidal Surface)
2. Computes the geometric intersection of the object footprint with the road corridor
3. Calculates:
   - On-Road Footprint Ratio: fraction of the obstacle resting on the drivable surface
   - Lateral Lane Blockage Percentage: % of drivable roadway width physically obstructed
4. Grades the Traffic Impact:
   - ROADSIDE_ADJACENT: Object outside or minimally touching road (Traffic clear)
   - PARTIAL_BLOCKAGE: 10% - 50% lane width blocked (Bottleneck / slow traffic)
   - CRITICAL_BLOCKAGE: > 50% lane width blocked (Road impassable / Emergency)
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import cv2


class RoadBlockageAnalyzer:
    """
    Analyzes spatial intersection between detected objects and the drivable road surface
    to determine actual road blockage vs roadside adjacency.
    """
    def __init__(self, road_polygon_normalized: Optional[List[Tuple[float, float]]] = None):
        """
        Args:
            road_polygon_normalized: Optional normalized polygon [(x,y), ...] defining the road corridor.
                                      Default: Standard perspective urban road trapezoid.
        """
        # Standard perspective urban roadway corridor (normalized [0, 1])
        # [top-left, top-right, bottom-right, bottom-left]
        self.default_road_poly = road_polygon_normalized or [
            (0.32, 0.45),  # vanishing horizon left
            (0.68, 0.45),  # vanishing horizon right
            (0.96, 1.00),  # near road bottom right (curb)
            (0.04, 1.00)   # near road bottom left (curb)
        ]

    def get_road_polygon(self, img_w: int, img_h: int) -> np.ndarray:
        """Converts normalized road polygon to pixel coordinates."""
        pts = [(int(x * img_w), int(y * img_h)) for (x, y) in self.default_road_poly]
        return np.array(pts, dtype=np.int32)

    def _get_road_span_at_y(self, y: float, img_w: int, img_h: int) -> Tuple[float, float]:
        """
        Calculates the left and right x-coordinates of the road corridor at vertical depth y.
        """
        poly = self.get_road_polygon(img_w, img_h)
        # poly points: 0=top-left, 1=top-right, 2=bottom-right, 3=bottom-left
        tl, tr, br, bl = poly[0], poly[1], poly[2], poly[3]

        y_clamped = max(float(tl[1]), min(float(bl[1]), y))
        top_y = float(tl[1])
        bot_y = float(bl[1])

        if bot_y == top_y:
            return (float(tl[0]), float(tr[0]))

        progress = (y_clamped - top_y) / (bot_y - top_y)

        # Interpolate left and right boundaries
        x_left = tl[0] + progress * (bl[0] - tl[0])
        x_right = tr[0] + progress * (br[0] - tr[0])

        return (x_left, x_right)

    def analyze_object_blockage(
        self,
        object_bbox: List[float],
        object_label: str,
        confidence: float,
        image_shape: Tuple[int, int]
    ) -> Dict[str, Any]:
        """
        Determines if a specific detected object blocks the drivable road.

        Args:
            object_bbox: [x1, y1, x2, y2]
            object_label: Label name (e.g., "fallen tree", "debris", "waste_pile")
            confidence: Detection confidence
            image_shape: (height, width)

        Returns:
            Dict containing blockage analysis, lane obstruction %, and civic verdict.
        """
        img_h, img_w = image_shape
        x1, y1, x2, y2 = object_bbox
        obj_w = max(1.0, x2 - x1)
        obj_h = max(1.0, y2 - y1)
        obj_area = obj_w * obj_h

        # The ground contact point/base of the object is in its bottom third
        y_contact = y1 + obj_h * 0.85
        road_left_x, road_right_x = self._get_road_span_at_y(y_contact, img_w, img_h)
        road_width_at_depth = max(1.0, road_right_x - road_left_x)

        # Compute lateral horizontal overlap with the road at this depth
        overlap_left = max(x1, road_left_x)
        overlap_right = min(x2, road_right_x)
        lateral_road_overlap = max(0.0, overlap_right - overlap_left)

        # Compute 2D polygon intersection area with road mask
        road_poly = self.get_road_polygon(img_w, img_h)
        road_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.fillPoly(road_mask, [road_poly], 255)

        obj_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.rectangle(obj_mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, -1)

        intersection_mask = cv2.bitwise_and(road_mask, obj_mask)
        intersection_area = float(cv2.countNonZero(intersection_mask))

        # Core Metrics
        on_road_fraction = round(intersection_area / obj_area, 3)
        lane_blockage_pct = round((lateral_road_overlap / road_width_at_depth) * 100.0, 1)

        # Civic Traffic Impact Classification
        if on_road_fraction < 0.15 or lane_blockage_pct < 10.0:
            blockage_status = "ROADSIDE_ADJACENT"
            traffic_impact = "CLEAR (UNOBSTRUCTED)"
            urgency = "LOW_MAINTENANCE"
            hazard_score = min(30.0, 10.0 + on_road_fraction * 40.0)
            action = f"{object_label.title()} is on the roadside/sidewalk. Drivable lanes are CLEAR. Schedule routine clearance."
        elif lane_blockage_pct <= 50.0:
            blockage_status = "PARTIAL_ROAD_BLOCKAGE"
            traffic_impact = "RESTRICTED (BOTTLE NECK)"
            urgency = "HIGH_PRIORITY"
            hazard_score = round(45.0 + (lane_blockage_pct / 50.0) * 30.0, 1)
            action = f"Partial road obstruction ({lane_blockage_pct}% lane width). Single-lane bottleneck. Dispatch Traffic Warden & Clearance Crew."
        else:
            blockage_status = "CRITICAL_ROAD_BLOCKAGE"
            traffic_impact = "IMPASSABLE (EMERGENCY)"
            urgency = "CRITICAL_EMERGENCY"
            hazard_score = round(min(100.0, 80.0 + (lane_blockage_pct - 50.0) * 0.4), 1)
            action = f"CRITICAL: Road is {lane_blockage_pct}% blocked by {object_label}! Traffic completely halted. Immediate Emergency Rapid Response required."

        return {
            "object_label": object_label,
            "bbox": object_bbox,
            "confidence": round(confidence, 4),
            "uncertainty": round(1.0 - confidence, 4),
            "on_road_fraction": on_road_fraction,
            "lane_blockage_pct": lane_blockage_pct,
            "blockage_status": blockage_status,
            "traffic_impact": traffic_impact,
            "urgency": urgency,
            "hazard_score": hazard_score,
            "action_required": action,
            "road_span_at_depth": (round(road_left_x, 1), round(road_right_x, 1)),
            "overlap_span": (round(overlap_left, 1), round(overlap_right, 1)) if lateral_road_overlap > 0 else None
        }

    def analyze_scene_blockages(
        self,
        candidate_objects: List[Dict[str, Any]],
        image_shape: Tuple[int, int]
    ) -> List[Dict[str, Any]]:
        """
        Analyzes all detected candidate objects in a scene and returns blockage assessments.
        """
        results = []
        for obj in candidate_objects:
            assessment = self.analyze_object_blockage(
                object_bbox=obj["bbox"],
                object_label=obj.get("class_name", "obstacle"),
                confidence=obj.get("confidence", 0.5),
                image_shape=image_shape
            )
            results.append(assessment)

        # Sort by hazard score descending (most severe blockages first)
        results.sort(key=lambda r: r["hazard_score"], reverse=True)
        return results

"""
Urban Sentinel - Waste Accumulation & Garbage Pile Clustering Engine
Transforms individual trash item detections into coherent municipal waste pile anomalies.

Key Concept:
A single discarded cup or wrapper is minor litter; a municipal grievance is triggered
when multiple waste items accumulate spatially into a "Garbage Dump / Waste Pile".

This module:
1. Performs Spatial Proximity Clustering on detected waste items
2. Computes the composite bounding envelope & convex hull of the pile
3. Calculates pile density, coverage area, and civic hazard severity
4. Distinguishes isolated litter from moderate/severe waste accumulation
"""

import math
from typing import List, Dict, Any, Tuple
import numpy as np
import cv2


class WastePileClusterer:
    """
    Clusters discrete waste item detections into continuous waste accumulation piles.
    """
    def __init__(self, proximity_threshold: float = 0.15, min_pile_items: int = 2):
        """
        Args:
            proximity_threshold: Normalized distance threshold for grouping items into the same pile
            min_pile_items: Minimum number of clustered items to constitute a municipal waste pile
        """
        self.proximity_threshold = proximity_threshold
        self.min_pile_items = min_pile_items

    @staticmethod
    def _box_center(box: List[float]) -> Tuple[float, float]:
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @staticmethod
    def _box_area(box: List[float]) -> float:
        x1, y1, x2, y2 = box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    def _normalized_distance(self, box_a: List[float], box_b: List[float], img_w: int, img_h: int) -> float:
        """Computes edge-to-edge normalized distance between two bounding boxes."""
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        # Compute Euclidean distance between closest edges
        dx = max(0.0, max(ax1, bx1) - min(ax2, bx2)) / float(img_w)
        dy = max(0.0, max(ay1, by1) - min(ay2, by2)) / float(img_h)

        return math.sqrt(dx * dx + dy * dy)

    def cluster_waste_items(
        self,
        detections: List[Dict[str, Any]],
        image_shape: Tuple[int, int]
    ) -> List[Dict[str, Any]]:
        """
        Groups individual trash items into waste accumulation piles.

        Args:
            detections: List of detection dicts with 'bbox' [x1, y1, x2, y2] and 'confidence'
            image_shape: (height, width)

        Returns:
            List of WastePile anomalies with pile metrics:
            - pile_id
            - bounding_box: [x1, y1, x2, y2] enclosing all items in the cluster
            - item_count: Number of discrete trash items
            - pile_area_pct: Area coverage relative to image
            - mean_confidence: Average detection confidence
            - anomaly_type: "ISOLATED_LITTER", "MODERATE_WASTE_PILE", or "SEVERE_MUNICIPAL_DUMP"
            - hazard_score: 0 - 100 civic urgency rating
            - clustered_items: list of raw detections inside this pile
        """
        img_h, img_w = image_shape
        total_img_area = float(img_w * img_h)

        if not detections:
            return []

        n = len(detections)
        visited = [False] * n
        clusters = []

        # Graph-based connected components using proximity threshold
        for i in range(n):
            if visited[i]:
                continue
            
            # Start a new cluster
            current_cluster = [i]
            visited[i] = True
            queue = [i]

            while queue:
                curr = queue.pop(0)
                for j in range(n):
                    if not visited[j]:
                        dist = self._normalized_distance(
                            detections[curr]["bbox"],
                            detections[j]["bbox"],
                            img_w,
                            img_h
                        )
                        if dist <= self.proximity_threshold:
                            visited[j] = True
                            current_cluster.append(j)
                            queue.append(j)

            clusters.append(current_cluster)

        # Formulate pile anomalies from clusters
        piles = []
        for idx, cluster_indices in enumerate(clusters):
            cluster_dets = [detections[i] for i in cluster_indices]
            item_count = len(cluster_dets)

            # Compute enclosing envelope
            min_x = min(d["bbox"][0] for d in cluster_dets)
            min_y = min(d["bbox"][1] for d in cluster_dets)
            max_x = max(d["bbox"][2] for d in cluster_dets)
            max_y = max(d["bbox"][3] for d in cluster_dets)

            # Expand envelope by 5% margin to encompass surrounding debris
            pad_x = (max_x - min_x) * 0.05
            pad_y = (max_y - min_y) * 0.05
            envelope = [
                max(0.0, min_x - pad_x),
                max(0.0, min_y - pad_y),
                min(float(img_w), max_x + pad_x),
                min(float(img_h), max_y + pad_y)
            ]

            pile_area = self._box_area(envelope)
            pile_area_pct = round((pile_area / total_img_area) * 100.0, 2)
            mean_conf = float(np.mean([d.get("confidence", 0.5) for d in cluster_dets]))

            # Categorize anomaly severity
            if item_count >= 5 or pile_area_pct >= 12.0:
                anomaly_type = "SEVERE_MUNICIPAL_DUMP"
                hazard_score = min(100.0, 70.0 + item_count * 3.0 + pile_area_pct * 0.8)
                action_required = "Immediate Solid Waste Management (SWM) Compactor Truck Dispatch"
            elif item_count >= self.min_pile_items or pile_area_pct >= 4.0:
                anomaly_type = "MODERATE_WASTE_PILE"
                hazard_score = min(75.0, 45.0 + item_count * 5.0 + pile_area_pct * 0.5)
                action_required = "Schedule Sanitation Sanitation Squad Route Pickup"
            else:
                anomaly_type = "ISOLATED_LITTER"
                hazard_score = min(35.0, 15.0 + item_count * 5.0)
                action_required = "Routine Street Sweeper Sweep-Through"

            piles.append({
                "pile_id": f"PILE-{idx+1:02d}",
                "envelope_bbox": [round(c, 2) for c in envelope],
                "item_count": item_count,
                "pile_area_pct": pile_area_pct,
                "mean_confidence": round(mean_conf, 4),
                "uncertainty": round(1.0 - mean_conf, 4),
                "anomaly_type": anomaly_type,
                "hazard_score": round(hazard_score, 1),
                "action_required": action_required,
                "clustered_items": cluster_dets
            })

        # Sort piles by hazard score descending
        piles.sort(key=lambda p: p["hazard_score"], reverse=True)
        return piles

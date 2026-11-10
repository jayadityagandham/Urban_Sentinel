"""
Urban Sentinel - Advanced Civic Anomaly Visualizer
Renders presentation-ready, high-resolution visual evidence overlays:
- Drivable Road Surface Corridor (translucent polygon)
- Road Blockage Footprint with lane obstruction percentage
- Clustered Waste Pile boundary envelopes with item count badges
- Unified Road Damage (potholes + cracks) with uncertainty tags
- Top Executive Incident HUD Banner with Hazard Index and Department Routing
"""

from typing import Dict, Any, List, Union, Tuple
from pathlib import Path
import cv2
import numpy as np


class AnomalyVisualizer:
    """
    Renders presentation-quality visual evidence for urban infrastructure anomalies.
    """
    # Color palette (BGR)
    COLOR_ROAD_CORRIDOR = (255, 180, 0)     # Translucent Cyan/Sky Blue
    COLOR_POTHOLE = (0, 0, 255)             # Bright Red
    COLOR_CRACK = (0, 140, 255)             # Vibrant Orange
    COLOR_WASTE_PILE = (0, 220, 255)        # Bright Yellow
    COLOR_OPEN_MANHOLE = (200, 0, 200)      # Neon Magenta/Purple
    COLOR_BLOCKAGE_CRIT = (0, 0, 255)       # Emergency Red
    COLOR_BLOCKAGE_PART = (0, 165, 255)     # Warning Orange
    COLOR_ROADSIDE_OK = (0, 220, 0)         # Clear Green

    @staticmethod
    def _draw_hud_banner(img: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
        """Renders executive municipal HUD banner at the top of the image."""
        h, w = img.shape[:2]
        banner_h = 70

        # Create dark translucent banner
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (20, 20, 25), -1)
        cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
        cv2.line(img, (0, banner_h), (w, banner_h), (0, 180, 255), 2)

        # Title
        cv2.putText(
            img,
            "URBAN SENTINEL: INFRASTRUCTURE ANOMALY ENGINE",
            (15, 24),
            cv2.FONT_HERSHEY_DUPLEX,
            0.65,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        hazard = result.get("overall_scene_hazard", 0.0)
        anom_count = result.get("anomaly_count", 0)

        # Hazard badge color
        if hazard >= 75:
            badge_color = (0, 0, 220)  # Red
            status_text = "CRITICAL HAZARD"
        elif hazard >= 45:
            badge_color = (0, 140, 255)  # Orange
            status_text = "MODERATE RISK"
        else:
            badge_color = (0, 180, 0)  # Green
            status_text = "NORMAL / LOW"

        # Right side: Hazard Score Badge
        badge_text = f"HAZARD: {hazard}/100 [{status_text}]"
        (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)
        badge_x = w - tw - 25
        cv2.rectangle(img, (badge_x - 10, 8), (w - 15, 36), badge_color, -1)
        cv2.putText(
            img,
            badge_text,
            (badge_x - 5, 26),
            cv2.FONT_HERSHEY_DUPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        # Sub-stats line
        fps = result.get("fps", 0.0)
        lat = result.get("latency_ms", 0.0)
        stats_str = f"Anomalies: {anom_count} | GPU Latency: {lat} ms ({fps} FPS) | Mode: UNIFIED MULTI-MODAL"
        cv2.putText(
            img,
            stats_str,
            (15, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1,
            cv2.LINE_AA
        )

        return img

    def render_inspection(
        self,
        image: Union[np.ndarray, str, Path],
        result: Dict[str, Any],
        output_path: Union[str, Path] = None,
        draw_road_corridor: bool = True
    ) -> np.ndarray:
        """
        Draws comprehensive anomaly overlays on the input image.
        """
        if isinstance(image, (str, Path)):
            img = cv2.imread(str(image))
        else:
            img = image.copy()

        h, w = img.shape[:2]

        # 1. Draw Drivable Road Corridor (translucent polygon)
        if draw_road_corridor:
            from src.road_blockage_analyzer import RoadBlockageAnalyzer
            analyzer = RoadBlockageAnalyzer()
            road_poly = analyzer.get_road_polygon(w, h)

            road_overlay = img.copy()
            cv2.fillPoly(road_overlay, [road_poly], self.COLOR_ROAD_CORRIDOR)
            cv2.addWeighted(road_overlay, 0.12, img, 0.88, 0, img)
            cv2.polylines(img, [road_poly], True, (255, 200, 0), 1, cv2.LINE_AA)

            # Corridor label
            cv2.putText(
                img,
                "DRIVABLE ROAD CORRIDOR",
                (road_poly[0][0] + 10, road_poly[0][1] + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 220, 100),
                1,
                cv2.LINE_AA
            )

        # 2. Draw Unified Road Damage (RDD2022)
        for rd in result.get("road_damage", []):
            x1, y1, x2, y2 = map(int, rd["bbox"])
            name = rd["defect_type"]
            conf = rd["confidence"]
            unc = rd.get("uncertainty", 1.0 - conf)

            is_pothole = "pothole" in name.lower()
            color = self.COLOR_POTHOLE if is_pothole else self.COLOR_CRACK

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"{name.upper()} {conf*100:.0f}% (Unc:{unc*100:.0f}%)"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(img, (x1, max(75, y1 - 20)), (x1 + tw + 6, max(95, y1)), color, -1)
            cv2.putText(img, label, (x1 + 3, max(89, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # 3. Draw Waste Accumulation Piles
        for pile in result.get("waste_piles", []):
            x1, y1, x2, y2 = map(int, pile["envelope_bbox"])
            items = pile["item_count"]
            area_pct = pile["pile_area_pct"]
            sev = pile["anomaly_type"]
            conf = pile["mean_confidence"]

            # Draw prominent dashed-effect double box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 4)
            cv2.rectangle(img, (x1, y1), (x2, y2), self.COLOR_WASTE_PILE, 2)

            pile_label = f"WASTE PILE: {items} ITEMS ({area_pct}% area) | {sev.replace('_', ' ')}"
            (tw, th), _ = cv2.getTextSize(pile_label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, max(75, y1 - 24)), (x1 + tw + 10, max(99, y1)), (0, 180, 220), -1)
            cv2.putText(img, pile_label, (x1 + 5, max(91, y1 - 7)), cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        # 4. Draw Road Blockages / Obstructions
        for b in result.get("blockage_assessments", []):
            status = b["blockage_status"]
            x1, y1, x2, y2 = map(int, b["bbox"])
            pct = b["lane_blockage_pct"]
            lbl = b["object_label"]

            if status == "CRITICAL_ROAD_BLOCKAGE":
                color = self.COLOR_BLOCKAGE_CRIT
                tag = f"CRITICAL ROAD BLOCKAGE: {pct}% OBSTRUCTED"
            elif status == "PARTIAL_ROAD_BLOCKAGE":
                color = self.COLOR_BLOCKAGE_PART
                tag = f"PARTIAL ROAD OBSTRUCTION: {pct}% LANE BLOCKED"
            else:
                color = self.COLOR_ROADSIDE_OK
                tag = f"ROADSIDE ADJACENT ({lbl}): TRAFFIC CLEAR"

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 3)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_DUPLEX, 0.48, 1)
            cv2.rectangle(img, (x1, max(75, y1 - 22)), (x1 + tw + 8, max(97, y1)), color, -1)
            cv2.putText(img, tag, (x1 + 4, max(91, y1 - 6)), cv2.FONT_HERSHEY_DUPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        # 5. Draw Open Manholes
        for mh in result.get("manhole_alerts", []):
            x1, y1, x2, y2 = map(int, mh["bbox"])
            st = mh["status"]
            conf = mh["confidence"]

            cv2.rectangle(img, (x1, y1), (x2, y2), self.COLOR_OPEN_MANHOLE, 3)
            mh_label = f"HAZARDOUS MANHOLE: {st.upper()} ({conf*100:.0f}%)"
            (tw, th), _ = cv2.getTextSize(mh_label, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, max(75, y1 - 24)), (x1 + tw + 8, max(99, y1)), self.COLOR_OPEN_MANHOLE, -1)
            cv2.putText(img, mh_label, (x1 + 4, max(91, y1 - 6)), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # 6. Top Executive HUD Banner
        img = self._draw_hud_banner(img, result)

        # Save to disk
        if output_path:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_p), img)

        return img

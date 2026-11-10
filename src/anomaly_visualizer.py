"""
Urban Sentinel - Advanced Civic Anomaly Visualizer
Renders publication-quality, presentation-grade visual evidence overlays:
- Precise bounding boxes for Potholes, Cracks, Manholes, Waste Dumps, and Blockages
- High-contrast badges with defect names, confidence %, and uncertainty tags
- Top Executive Municipal Incident HUD Banner with Hazard Index and Department Routing
- No artificial static geometric artifacts or fake road trapezoids.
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
    COLOR_POTHOLE = (30, 30, 255)            # Bright Red
    COLOR_CRACK = (0, 140, 255)              # Vibrant Orange
    COLOR_WASTE_PILE = (0, 215, 255)         # Bright Yellow/Gold
    COLOR_MANHOLE_OPEN = (50, 0, 255)        # Hazard Crimson Red
    COLOR_MANHOLE_SECURED = (255, 200, 0)    # Cyan / Secured Infrastructure
    COLOR_BLOCKAGE_CRIT = (0, 0, 255)        # Emergency Red
    COLOR_BLOCKAGE_PART = (0, 165, 255)      # Warning Orange
    COLOR_ROADSIDE_OK = (0, 220, 0)          # Clear Green
    COLOR_WATER_LEAK = (255, 170, 0)         # Aqua / Sky Blue
    COLOR_WATER_VERIFIED = (255, 100, 0)     # High-priority Deep Marine Blue

    @staticmethod
    def _draw_hud_banner(img: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
        """Renders executive municipal HUD banner at the top of the image."""
        h, w = img.shape[:2]
        vlm_trans = result.get("vlm_transcription")
        verif_hud = result.get("verification_hud")

        if vlm_trans and verif_hud:
            banner_h = 120
        elif vlm_trans or verif_hud:
            banner_h = 98
        else:
            banner_h = 75

        # Create dark translucent banner
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (18, 20, 24), -1)
        cv2.addWeighted(overlay, 0.88, img, 0.12, 0, img)
        cv2.line(img, (0, banner_h), (w, banner_h), (0, 180, 255), 2)

        # Title
        model_tag = " [VLM MODE - RTX 4080]" if vlm_trans else ""
        cv2.putText(
            img,
            f"URBAN SENTINEL: MUNICIPAL INFRASTRUCTURE INSPECTION{model_tag}",
            (15, 26),
            cv2.FONT_HERSHEY_DUPLEX,
            0.60,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        hazard = result.get("overall_scene_hazard", 0.0)
        anom_count = result.get("anomaly_count", 0)
        is_studio = result.get("is_studio_image", False)

        # Hazard badge color
        if verif_hud and verif_hud.get("status") == "DISMISSED":
            badge_color = (180, 120, 0)   # Teal/Marine Blue
            status_text = f"FALSE ALARM DISMISSED (+${verif_hud.get('cost_saved', 0):.0f} SAVED)"
            primary_dept = "Stormwater Runoff & Routine Maintenance"
        elif verif_hud and verif_hud.get("status") == "VERIFIED":
            badge_color = (0, 0, 220)    # Hazard Red
            status_text = f"OBJECTIVE 2: VERIFIED TICKET [{verif_hud.get('dept_tag', 'HMWSSB')}]"
            primary_dept = verif_hud.get("dept", "Emergency Municipal Operations")
        elif is_studio:
            badge_color = (60, 60, 60)   # Slate Neutral Gray
            status_text = "CATALOG / STUDIO ITEM"
            primary_dept = "No Action Required (Studio Catalog Specimen)"
        elif hazard >= 75:
            badge_color = (0, 0, 220)    # Red
            status_text = "CRITICAL HAZARD"
        elif hazard >= 40:
            badge_color = (0, 140, 255)  # Orange
            status_text = "MODERATE RISK"
        elif hazard > 0:
            badge_color = (0, 180, 0)    # Green
            status_text = "LOW / SECURED"
        else:
            badge_color = (80, 80, 80)   # Neutral Gray
            status_text = "NO HAZARD DETECTED"

        # Right side: Hazard Score Badge
        badge_text = f"HAZARD: {hazard}/100 [{status_text}]"
        (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)
        badge_x = w - tw - 25
        cv2.rectangle(img, (badge_x - 10, 8), (w - 15, 38), badge_color, -1)
        cv2.putText(
            img,
            badge_text,
            (badge_x - 5, 28),
            cv2.FONT_HERSHEY_DUPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        # Sub-stats line: anomalies count + latency + active department
        if not is_studio:
            primary_dept = "Routine Surveillance"
            for a in result.get("anomalies", []):
                if a.get("hazard_index", 0) >= 30:
                    primary_dept = a.get("department", primary_dept)
                    break

        fps = result.get("fps", 0.0)
        lat = result.get("latency_ms", 0.0)
        stats_str = f"Anomalies: {anom_count} | GPU Latency: {lat} ms ({fps} FPS) | Action: {primary_dept}"
        cv2.putText(
            img,
            stats_str,
            (15, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (210, 210, 210),
            1,
            cv2.LINE_AA
        )

        # VLM Transcription Line
        y_cursor = 80
        if vlm_trans:
            cv2.putText(
                img,
                f"VLM TRANSCRIPTION: \"{vlm_trans}\"",
                (15, y_cursor),
                cv2.FONT_HERSHEY_DUPLEX,
                0.46,
                (0, 220, 255),
                1,
                cv2.LINE_AA
            )
            y_cursor += 24

        # Objective 2 Verification Line
        if verif_hud:
            v_text = verif_hud.get("text", "")
            v_color = (0, 235, 120) if verif_hud.get("status") == "VERIFIED" else (255, 215, 60)
            cv2.putText(
                img,
                f"OBJECTIVE 2 VERIFICATION: {v_text}",
                (15, y_cursor),
                cv2.FONT_HERSHEY_DUPLEX,
                0.45,
                v_color,
                1,
                cv2.LINE_AA
            )

        return img

    def render_inspection(
        self,
        image: Union[np.ndarray, str, Path],
        result: Dict[str, Any],
        output_path: Union[str, Path] = None
    ) -> np.ndarray:
        """
        Draws comprehensive anomaly overlays on the input image.
        """
        if isinstance(image, (str, Path)):
            img = cv2.imread(str(image))
        else:
            img = image.copy()

        h, w = img.shape[:2]
        has_vlm = bool(result.get("vlm_transcription"))
        has_verif = bool(result.get("verification_hud"))
        banner_min_y = 126 if (has_vlm and has_verif) else (104 if (has_vlm or has_verif) else 82)

        # 1. Draw Road Surface Damage (Potholes + Cracks)
        for rd in result.get("road_damage", []):
            x1, y1, x2, y2 = map(int, rd["bbox"])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            name = rd["defect_type"]
            conf = rd["confidence"]
            unc = rd.get("uncertainty", 1.0 - conf)

            is_pothole = "pothole" in name.lower()
            color = self.COLOR_POTHOLE if is_pothole else self.COLOR_CRACK

            # Draw double outline box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 4)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            label = f"{name.upper()} {conf*100:.0f}% (Unc:{unc*100:.0f}%)"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
            badge_y1 = max(banner_min_y, y1 - 22)
            cv2.rectangle(img, (x1, badge_y1), (x1 + tw + 8, badge_y1 + th + 6), color, -1)
            cv2.putText(img, label, (x1 + 4, badge_y1 + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

        # 2. Draw Manhole & Drainage Structures
        for mh in result.get("manhole_alerts", []):
            x1, y1, x2, y2 = map(int, mh["bbox"])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            status = mh.get("status", "manhole")
            conf = mh["confidence"]
            display_label = mh.get("display_label")

            is_hazard = mh.get("is_hazard", any(k in status.lower() for k in ["open", "uncovered", "broke", "lose"]))
            color = self.COLOR_MANHOLE_OPEN if is_hazard else self.COLOR_MANHOLE_SECURED

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 4)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            label = display_label or (f"HAZARDOUS MANHOLE: {status.upper()} ({conf*100:.0f}%)" if is_hazard else f"DRAINAGE: {status.upper()} ({conf*100:.0f}%)")

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            badge_y1 = max(banner_min_y, y1 - 22)
            cv2.rectangle(img, (x1, badge_y1), (x1 + tw + 8, badge_y1 + th + 6), color, -1)
            cv2.putText(img, label, (x1 + 4, badge_y1 + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255) if is_hazard else (0, 0, 0), 1, cv2.LINE_AA)

        # 3. Draw Waste Accumulation Dumps / Piles
        for pile in result.get("waste_piles", []):
            if pile.get("anomaly_type") == "ISOLATED_LITTER":
                continue  # Suppress isolated litter from visual hazard banners

            x1, y1, x2, y2 = map(int, pile["envelope_bbox"])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            area_pct = pile["pile_area_pct"]
            conf = pile["mean_confidence"]

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 4)
            cv2.rectangle(img, (x1, y1), (x2, y2), self.COLOR_WASTE_PILE, 2)

            pile_label = f"WASTE ACCUMULATION DUMP ({area_pct}% AREA) | {conf*100:.0f}%"
            (tw, th), _ = cv2.getTextSize(pile_label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            badge_y1 = max(banner_min_y, y1 - 22)
            cv2.rectangle(img, (x1, badge_y1), (x1 + tw + 8, badge_y1 + th + 6), (0, 190, 230), -1)
            cv2.putText(img, pile_label, (x1 + 4, badge_y1 + th + 1), cv2.FONT_HERSHEY_DUPLEX, 0.44, (0, 0, 0), 1, cv2.LINE_AA)

        # 4. Draw Road Blockages / Obstructions (ONLY if genuine road obstruction)
        for b in result.get("blockage_assessments", []):
            status = b["blockage_status"]
            if status == "ROADSIDE_ADJACENT":
                continue  # Don't clutter roadside objects with red blockage boxes

            x1, y1, x2, y2 = map(int, b["bbox"])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            pct = b["lane_blockage_pct"]
            lbl = b["object_label"]

            if status == "CRITICAL_ROAD_BLOCKAGE":
                color = self.COLOR_BLOCKAGE_CRIT
                tag = f"CRITICAL ROAD BLOCKAGE: {pct}% OBSTRUCTED"
            else:
                color = self.COLOR_BLOCKAGE_PART
                tag = f"PARTIAL ROAD OBSTRUCTION: {pct}% LANE BLOCKED"

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 4)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)

            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_DUPLEX, 0.48, 1)
            badge_y1 = max(78, y1 - 24)
            cv2.rectangle(img, (x1, badge_y1), (x1 + tw + 10, badge_y1 + th + 8), color, -1)
            cv2.putText(img, tag, (x1 + 5, badge_y1 + th + 2), cv2.FONT_HERSHEY_DUPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        # 5. Draw Surface Water Leakages & Pipeline Ruptures
        for wl in result.get("water_leaks", []):
            x1, y1, x2, y2 = map(int, wl["bbox"])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            conf = wl["confidence"]
            unc = wl.get("uncertainty", 1.0 - conf)
            is_corroborated = wl.get("corroborated_by_acoustic", False)

            color = self.COLOR_WATER_VERIFIED if is_corroborated else self.COLOR_WATER_LEAK
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 4)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)

            if is_corroborated:
                joint_conf = wl.get("joint_confidence", 0.96)
                leak_tag = f"ACOUSTIC CORROBORATED: UNDERGROUND PIPE RUPTURE ({joint_conf*100:.0f}%)"
            else:
                leak_tag = f"SURFACE WATER LEAKAGE {conf*100:.0f}% (Unc:{unc*100:.0f}%) [ACOUSTIC VERIF REQ]"

            (tw, th), _ = cv2.getTextSize(leak_tag, cv2.FONT_HERSHEY_DUPLEX, 0.46, 1)
            badge_y1 = max(banner_min_y, y1 - 24)
            cv2.rectangle(img, (x1, badge_y1), (x1 + tw + 10, badge_y1 + th + 8), color, -1)
            cv2.putText(img, leak_tag, (x1 + 5, badge_y1 + th + 2), cv2.FONT_HERSHEY_DUPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

        # 6. Top Executive HUD Banner
        img = self._draw_hud_banner(img, result)

        # Save to disk
        if output_path:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_p), img)

        return img

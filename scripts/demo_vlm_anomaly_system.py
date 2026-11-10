"""
Urban Sentinel - Vision-Language Model (VLM) Infrastructure Anomaly Demonstration
Showcases state-of-the-art multimodal Foundation Model perception on RTX 4080:
1. Natural-Language Scene Transcription (BLIP)
2. Open-Vocabulary Grounded Spatial Localization (OWLv2 Vision Transformer)
3. Elimination of crude/jittery bounding boxes
4. Automated Municipal Hazard Scoring & Verification-Before-Action routing
"""

import sys
import json
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from src.vlm_anomaly_engine import VisionLanguageAnomalyEngine
from src.anomaly_visualizer import AnomalyVisualizer

PRED_DIR = PROJECT_ROOT / "results" / "predictions" / "vlm_system"
PRED_DIR.mkdir(parents=True, exist_ok=True)


def banner(title: str):
    print(f"\n{'='*75}")
    print(f"  {title}")
    print(f"{'='*75}")


def main():
    banner("URBAN SENTINEL: VISION-LANGUAGE MODEL (VLM) PERCEPTION BENCHMARK")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"  Compute Device: {gpu}")
    print(f"  Architecture:   OWLv2 (ViT-B/16 Grounding) + BLIP (Scene Transcription)")
    print(f"  Environment:    PyTorch {torch.__version__} with CUDA {torch.version.cuda}")

    engine = VisionLanguageAnomalyEngine()
    visualizer = AnomalyVisualizer()

    demonstrations = [
        {
            "id": "SCENARIO 1",
            "title": "Road Surface Failure (Pothole Crater)",
            "path": PROJECT_ROOT / "data" / "pothole_test" / "images" / "0040_jpg.rf.ce9dde51c6f4e3fdfb4ad43b0ab1a623.jpg",
            "out_name": "vlm_scenario1_pothole_transcribed.jpg"
        },
        {
            "id": "SCENARIO 2",
            "title": "Co-occurring Defects (Pothole & Storm Drain Grate in Same Frame)",
            "path": PROJECT_ROOT / "data" / "pothole_test" / "images" / "0081_jpg.rf.d1735a9bb243cb526d9e3e094531c94b.jpg",
            "out_name": "vlm_scenario2_co_occurring_grate_and_pothole.jpg"
        },
        {
            "id": "SCENARIO 3",
            "title": "Catalog Specimen Filter (Paint Can on White Studio Backdrop)",
            "path": PROJECT_ROOT / "data" / "garbage_test" / "metal1000_jpg.rf.f972491130c59d3bff7e97b22e8e2980.jpg",
            "out_name": "vlm_scenario3_catalog_specimen_filtered.jpg"
        },
        {
            "id": "SCENARIO 4",
            "title": "Critical Road Obstruction (Fallen Tree Across Traffic Lanes)",
            "path": PROJECT_ROOT / "data" / "fallen_tree_road_blocked.jpg",
            "out_name": "vlm_scenario4_fallen_tree_blockage.jpg"
        }
    ]

    results_summary = []

    for demo in demonstrations:
        banner(f"{demo['id']}: {demo['title']}")
        img_p = demo["path"]
        out_p = PRED_DIR / demo["out_name"]

        res = engine.inspect_scene(img_p)
        visualizer.render_inspection(img_p, res, output_path=out_p)

        print(f"  Input File:           {img_p.name}")
        print(f"  VLM Transcription:    \"{res.get('vlm_transcription', 'N/A')}\"")
        print(f"  Scene Classification: {res.get('scene_classification', 'URBAN_ROADWAY')}")
        print(f"  Overall Scene Hazard: {res['overall_scene_hazard']}/100")
        print(f"  Anomalies Localized:  {res['anomaly_count']}")
        print(f"  Inference Latency:    {res['latency_ms']} ms ({res['fps']} FPS)")

        for a in res["anomalies"]:
            print(f"    * [{a['category']}] {a['title']}")
            print(f"      Box: {a['bbox']} | Hazard: {a['hazard_index']}/100 | Verification: {a['verification_status']}")
            print(f"      Routing: {a['department']}")

        print(f"  Visual Saved:         {out_p.name}")

        results_summary.append({
            "scenario": demo["title"],
            "image": img_p.name,
            "transcription": res.get("vlm_transcription", ""),
            "hazard_score": res["overall_scene_hazard"],
            "anomalies": res["anomaly_count"],
            "latency_ms": res["latency_ms"],
            "visual_file": out_p.name
        })

    # Save benchmark summary
    summary_path = PROJECT_ROOT / "results" / "vlm_anomaly_system_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)

    banner("VLM PERCEPTION DEMONSTRATION COMPLETE")
    print(f"  Saved JSON benchmark to: {summary_path}")
    print(f"  All VLM annotated images saved to: {PRED_DIR}\n")


if __name__ == "__main__":
    main()

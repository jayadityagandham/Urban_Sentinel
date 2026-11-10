"""
Urban Sentinel - Master Civic Infrastructure Anomaly Predictor
Supports both:
1. Master Anomaly Mode: Unified Road Damage + Waste Pile Clustering + Road Blockage + Manhole Safety + Acoustic Leaks
2. Legacy Detection Mode: Single-category raw YOLO bounding boxes

Usage:
  # Master Anomaly Mode (Recommended)
  python predict.py --anomaly
  python predict.py --anomaly --image path/to/road_scene.jpg

  # Single category inspection
  python predict.py --type rdd
  python predict.py --type garbage
  python predict.py --type manhole
"""

import argparse
from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

MODELS_MAP = {
    "rdd": (MODELS_DIR / "rdd2022_yolov8.pt", "Unified Road Damage (Potholes + Cracks)"),
    "garbage": (MODELS_DIR / "civic_anomalies_yolov8.pt", "Waste & Civic Anomalies"),
    "manhole": (MODELS_DIR / "manhole_detector_yolov8.pt", "Manhole Safety Inspector")
}


def pick_sample_image(category: str) -> Path:
    if category == "garbage":
        imgs = list((PROJECT_ROOT / "data" / "garbage_test").glob("*.jpg"))
        if imgs:
            return imgs[0]
    imgs = list((PROJECT_ROOT / "data" / "pothole_test" / "images").glob("*.jpg"))
    if imgs:
        return imgs[0]
    raise FileNotFoundError("No sample test images found.")


def run_vlm_anomaly_mode(image_path: Path, output_path: str = None):
    """Executes Vision-Language Model (VLM) grounded anomaly inspection & transcription."""
    from src.vlm_anomaly_engine import VisionLanguageAnomalyEngine
    from src.anomaly_visualizer import AnomalyVisualizer

    print("\n" + "=" * 70)
    print("  URBAN SENTINEL: VISION-LANGUAGE MODEL (VLM) PERCEPTION")
    print("  Powered by OWLv2 (Grounded Open-Vocabulary ViT) + BLIP (Scene Transcriber)")
    print("=" * 70)
    print(f"  Target Image: {image_path.name}")

    engine = VisionLanguageAnomalyEngine()
    visualizer = AnomalyVisualizer()

    res = engine.inspect_scene(image_path)

    print(f"\n  [VLM SCENE TRANSCRIPTION]")
    print(f"  * \"{res.get('vlm_transcription', 'N/A')}\"")

    print(f"\n  [INSPECTION RESULTS]")
    print(f"  * Total Anomalies Detected: {res['anomaly_count']}")
    print(f"  * Overall Scene Hazard:     {res['overall_scene_hazard']}/100")
    print(f"  * GPU Latency:              {res['latency_ms']} ms ({res['fps']} FPS)")

    for a in res["anomalies"]:
        print(f"\n    >> [{a['category']}] - {a['title']}")
        print(f"       Severity: {a['severity']:<8} | Hazard: {a['hazard_index']}/100 | Verification: {a['verification_status']}")
        print(f"       Routing:  {a['department']}")
        print(f"       Action:   {a['action']}")

    out_p = Path(output_path) if output_path else (RESULTS_DIR / f"vlm_assessment_{image_path.name}")
    visualizer.render_inspection(image_path, res, output_path=out_p)
    print("\n" + "-" * 70)
    print(f"  Annotated VLM visual evidence saved to: {out_p}\n")


def run_verification_mode(image_path: Path, output_path: str = None):
    """Executes closed-loop Objective 1 (VLM Perception) + Objective 2 (Verification Policy)."""
    from src.vlm_anomaly_engine import VisionLanguageAnomalyEngine
    from src.uncertainty_verification_policy import UncertaintyVerificationPolicyEngine
    from src.anomaly_visualizer import AnomalyVisualizer

    print("\n" + "=" * 70)
    print("  URBAN SENTINEL: OBJECTIVES 1 & 2 CLOSED-LOOP VERIFICATION")
    print("  Perception (VLM) + Evidence Acquisition Policy (Verification-Before-Action)")
    print("=" * 70)
    print(f"  Target Image: {image_path.name}")

    vlm = VisionLanguageAnomalyEngine()
    policy = UncertaintyVerificationPolicyEngine()
    visualizer = AnomalyVisualizer()

    res = vlm.inspect_scene(image_path)
    h, w = res["image_shape"]
    print(f"\n  [VLM SCENE TRANSCRIPTION]: \"{res.get('vlm_transcription', 'N/A')}\"")
    print(f"  * Anomalies Detected: {res['anomaly_count']}")

    decisions = []
    for a in res.get("anomalies", []):
        d = policy.evaluate_candidate_incident(
            defect_type=a["defect_type"],
            category=a["category"],
            confidence=a["confidence"],
            bbox=a["bbox"],
            image_shape=(h, w)
        )
        decisions.append(d)
        print(f"\n    >> Candidate: [{d.category}] {d.defect_type}")
        print(f"       Policy Zone:  [{d.policy_zone}]")
        if d.secondary_modality_queried:
            print(f"       Queried:      {d.secondary_modality_queried}")
        print(f"       Decision:     [{d.final_verification_status}]")
        print(f"       Joint Conf:   {d.joint_confidence*100:.1f}% (Uncertainty: {d.joint_uncertainty*100:.1f}%)")
        print(f"       Routing:      {d.department}")
        print(f"       Work Order:   {d.work_order_action}")
        if d.cost_saved_usd > 0:
            print(f"       Cost Saved:   ${d.cost_saved_usd:.2f} (False dispatch prevented!)")

    out_p = Path(output_path) if output_path else (RESULTS_DIR / f"verified_{image_path.name}")
    visualizer.render_inspection(image_path, res, output_path=out_p)
    print("\n" + "-" * 70)
    print(f"  Verified visual evidence saved to: {out_p}\n")


def run_master_anomaly_mode(image_path: Path, output_path: str = None):
    """Executes full municipal anomaly assessment on the image."""
    from src.civic_anomaly_engine import CivicAnomalyEngine
    from src.anomaly_visualizer import AnomalyVisualizer

    print("\n" + "=" * 70)
    print("  URBAN SENTINEL: MASTER CIVIC ANOMALY INFERENCE")
    print("=" * 70)
    print(f"  Target Image: {image_path.name}")

    engine = CivicAnomalyEngine()
    visualizer = AnomalyVisualizer()

    res = engine.inspect_scene(image_path)

    print(f"\n  [INSPECTION RESULTS]")
    print(f"  * Total Anomalies Detected: {res['anomaly_count']}")
    print(f"  * Overall Scene Hazard:     {res['overall_scene_hazard']}/100")
    print(f"  * GPU Latency:              {res['latency_ms']} ms ({res['fps']} FPS)")

    for a in res["anomalies"]:
        print(f"\n    >> [{a['category']}] - {a['title']}")
        print(f"       Severity: {a['severity']:<8} | Hazard: {a['hazard_index']}/100 | Verification: {a['verification_status']}")
        print(f"       Routing:  {a['department']}")
        print(f"       Action:   {a['action']}")

    out_p = Path(output_path) if output_path else (RESULTS_DIR / f"anomaly_assessment_{image_path.name}")
    visualizer.render_inspection(image_path, res, output_path=out_p)
    print("\n" + "-" * 70)
    print(f"  Annotated visual evidence saved to: {out_p}\n")


def run_legacy_detector_mode(category: str, image_path: Path, conf: float, output_path: str = None):
    """Runs raw YOLO detection on the category."""
    from src.detector import UrbanAnomalyDetector
    from src.visualizer import draw_detections

    m_path, desc = MODELS_MAP[category]
    detector = UrbanAnomalyDetector(model_path=m_path, conf_threshold=conf)
    res = detector.predict(image_path, conf=conf)

    print(f"\n  >> [{category.upper()} - {desc}] Latency: {res['latency_ms']} ms ({res['fps']} FPS)")
    for d in res["detections"]:
        print(f"     * Found: {d['class_name'].upper():<20} | Conf: {d['confidence']*100:.1f}% | Uncertainty: {d['uncertainty']*100:.1f}%")

    out_p = Path(output_path) if output_path else (RESULTS_DIR / f"demo_output_{category}_{image_path.name}")
    draw_detections(image_path, res["detections"], output_path=out_p, show_uncertainty=True)
    print(f"  Visual output saved to: {out_p}\n")


def main():
    parser = argparse.ArgumentParser(description="Urban Sentinel Anomaly Predictor")
    parser.add_argument("--batch", action="store_true", help="Batch process all images uploaded to data/user_test_uploads/")
    parser.add_argument("--verify", action="store_true", help="Run Closed-Loop Objectives 1 & 2 Verification (VLM + Uncertainty Policy)")
    parser.add_argument("--vlm", action="store_true", help="Run Vision-Language Model (VLM) Grounded Perception (OWLv2 + BLIP)")
    parser.add_argument("--anomaly", action="store_true", help="Run Master Anomaly Assessment Engine")
    parser.add_argument("--type", type=str, default="rdd", choices=["rdd", "garbage", "manhole"], help="Single detection category")
    parser.add_argument("--image", type=str, default=None, help="Input image path (optional)")
    parser.add_argument("--conf", type=float, default=0.20, help="Confidence threshold")
    parser.add_argument("--output", type=str, default=None, help="Output image path")
    args = parser.parse_args()

    if args.batch:
        from scripts.process_user_uploads import process_user_uploads
        process_user_uploads()
        return

    # Select image
    if args.image:
        img_path = Path(args.image)
    else:
        img_path = pick_sample_image("garbage" if args.type == "garbage" else "rdd")
        print(f"No image supplied. Auto-selected representative sample: {img_path.name}")

    if args.verify:
        run_verification_mode(img_path, args.output)
    elif args.vlm:
        run_vlm_anomaly_mode(img_path, args.output)
    elif args.anomaly:
        run_master_anomaly_mode(img_path, args.output)
    else:
        run_legacy_detector_mode(args.type, img_path, args.conf, args.output)


if __name__ == "__main__":
    main()

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image
import cv2

from src.vlm_anomaly_engine import VisionLanguageAnomalyEngine

def main():
    engine = VisionLanguageAnomalyEngine()
    test_images = [
        "data/road_blockage_barrier.jpg",
        "data/street_garbage_dump_massive.jpg",
        "data/street_water_pipeline_burst.jpg"
    ]
    
    for img_path in test_images:
        p = Path(img_path)
        if not p.exists():
            print(f"File not found: {p}")
            continue
        pil_img = Image.open(str(p)).convert("RGB")
        caption = engine.transcribe_scene(pil_img)
        print(f"=== {p.name} ===")
        print(f"  Transcription: '{caption}'")
        res = engine.inspect_scene(str(p), detection_threshold=0.15)
        print(f"  Anomalies detected: {res['anomaly_count']}")
        for a in res["anomalies"]:
            print(f"    - {a['title']} | Conf: {a['confidence']:.2f} | BBox: {a['bbox']}")
        print(f"  Overall Hazard: {res['overall_scene_hazard']}/100\n")

if __name__ == "__main__":
    main()

"""
Setup models in local models/ directory.
"""
from pathlib import Path
from huggingface_hub import hf_hub_download
import shutil

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# 1. RDD2022 Multi-class Road Damage Model (Alligator crack, Transverse crack, Longitudinal crack, Pothole, Other)
print("Setting up RDD2022 Road Damage model (ozair23/yolov8-road-damage-detector)...")
rdd_pt = hf_hub_download("ozair23/yolov8-road-damage-detector", "best.pt")
rdd_dest = MODELS_DIR / "rdd2022_yolov8.pt"
shutil.copy2(rdd_pt, rdd_dest)
print(f"Saved {rdd_dest} ({round(rdd_dest.stat().st_size/1e6, 2)} MB)")

# 2. Pothole Specialist Model (ZiaPratama/Yolov8_Pothole)
print("Setting up Pothole Specialist model (ZiaPratama/Yolov8_Pothole)...")
pothole_pt = hf_hub_download("ZiaPratama/Yolov8_Pothole", "best.pt")
pothole_dest = MODELS_DIR / "pothole_yolov8.pt"
shutil.copy2(pothole_pt, pothole_dest)
print(f"Saved {pothole_dest} ({round(pothole_dest.stat().st_size/1e6, 2)} MB)")

print("All models ready in models/!")

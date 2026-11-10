"""
Urban Sentinel - Dataset Preparation Script
Downloads test splits with real annotations from Hugging Face Hub.
"""

import os
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "pothole_test"
IMG_DIR = DATA_DIR / "images"
LBL_DIR = DATA_DIR / "labels"

IMG_DIR.mkdir(parents=True, exist_ok=True)
LBL_DIR.mkdir(parents=True, exist_ok=True)

print("Fetching dataset file listing from Hugging Face: Ryukijano/Pothole-detection-Yolov8...")
api = HfApi()
repo_id = "Ryukijano/Pothole-detection-Yolov8"
all_files = api.list_repo_files(repo_id, repo_type="dataset")

test_imgs = [f for f in all_files if f.startswith("test/images/")]
test_lbls = [f for f in all_files if f.startswith("test/labels/")]

print(f"Found {len(test_imgs)} test images and {len(test_lbls)} test labels.")

# Download up to 60 test images and labels for rapid, thorough evaluation
num_eval = min(60, len(test_imgs))
print(f"Downloading {num_eval} test samples to {DATA_DIR}...")

for i in range(num_eval):
    img_f = test_imgs[i]
    lbl_f = test_lbls[i]
    
    local_img = hf_hub_download(repo_id=repo_id, filename=img_f, repo_type="dataset")
    local_lbl = hf_hub_download(repo_id=repo_id, filename=lbl_f, repo_type="dataset")
    
    target_img = IMG_DIR / Path(img_f).name
    target_lbl = LBL_DIR / Path(lbl_f).name
    
    if not target_img.exists():
        import shutil
        shutil.copy2(local_img, target_img)
    if not target_lbl.exists():
        import shutil
        shutil.copy2(local_lbl, target_lbl)

print(f"Successfully prepared {len(list(IMG_DIR.glob('*.jpg')))} test images and {len(list(LBL_DIR.glob('*.txt')))} ground-truth labels!")

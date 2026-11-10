# Urban Sentinel: User Test Upload Predictions Report

**Generated At:** 2026-11-10 15:54:25  
**Target Hardware:** NVIDIA GeForce RTX 4080  
**Total Images Processed:** 3  

---

## 1. Summary of Predictions

| Image File | VLM Scene Transcription | Primary Defect Verified | Joint Conf | Hazard Score | Assigned Department | Latency |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| **pothhole.JPG** | *"A pothole in the road"* | pothole | **90.9%** | 89.1/100 | GHMC / PWD Road Maintenance Division | 379.7 ms |
| **treefallenonroad.jpg** | *"A fallen tree lies on the side of a road"* | CRITICAL_ROADWAY_BLOCKAGE_VERIFIED | **67.8%** | 88.2/100 | Traffic Police & Disaster Response Force (DRF) | 1096.6 ms |
| **water-mains-leak-C5DF1M.jpg** | *"A dog drinking water from a fountain on a street in london, england - stock image"* | UNDERGROUND_WATER_MAIN_BURST | **100.0%** | 96.0/100 | HMWSSB Emergency Water Transmission Division | 703.5 ms |


---

## 2. Output Folders
* **Annotated Visual Evidence:** `results/user_test_predictions/annotated_images/`
* **Municipal JSON Work Orders:** `results/user_test_predictions/municipal_tickets/`

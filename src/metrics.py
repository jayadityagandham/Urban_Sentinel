"""
Urban Sentinel - Evaluation Metrics
Calculates Precision, Recall, F1, mAP@50, mAP@50-95, and Latency/FPS for urban anomaly detection.
"""

import numpy as np
from typing import List, Dict, Any, Tuple

def box_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Computes Intersection over Union (IoU) of two boxes [x1, y1, x2, y2].
    """
    b1_x1, b1_y1, b1_x2, b1_y2 = box1
    b2_x1, b2_y1, b2_x2, b2_y2 = box2

    inter_x1 = max(b1_x1, b2_x1)
    inter_y1 = max(b1_y1, b2_y1)
    inter_x2 = min(b1_x2, b2_x2)
    inter_y2 = min(b1_y2, b2_y2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    b1_area = max(0.0, b1_x2 - b1_x1) * max(0.0, b1_y2 - b1_y1)
    b2_area = max(0.0, b2_x2 - b2_x1) * max(0.0, b2_y2 - b2_y1)

    union_area = b1_area + b2_area - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / union_area

def compute_ap_curve(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """
    Computes Average Precision (AP) using standard 101-point interpolation or AUC.
    """
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))

    # Compute precision envelope
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

    # Integrate area under curve
    i = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    return float(ap)

def evaluate_detections(
    ground_truths: List[List[Dict[str, Any]]],
    predictions: List[List[Dict[str, Any]]],
    iou_thresholds: List[float] = None
) -> Dict[str, Any]:
    """
    ground_truths: list of images, each has list of {"bbox": [x1, y1, x2, y2], "class_name": str}
    predictions: list of images, each has list of {"bbox": [x1, y1, x2, y2], "confidence": float, "class_name": str}
    """
    if iou_thresholds is None:
        iou_thresholds = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

    total_gt = sum(len(gts) for gts in ground_truths)
    total_pred = sum(len(preds) for preds in predictions)

    if total_gt == 0:
        return {"precision": 0.0, "recall": 0.0, "map50": 0.0, "map50_95": 0.0, "f1": 0.0}

    aps_per_iou = []

    for iou_th in iou_thresholds:
        # Flatten all predictions sorted by confidence descending
        all_preds = []
        for img_idx, preds in enumerate(predictions):
            for p in preds:
                all_preds.append((p["confidence"], img_idx, p["bbox"], p["class_name"]))
        all_preds.sort(key=lambda x: x[0], reverse=True)

        matched_gt = {img_idx: set() for img_idx in range(len(ground_truths))}
        tp = np.zeros(len(all_preds))
        fp = np.zeros(len(all_preds))

        for p_idx, (_, img_idx, pred_box, pred_cls) in enumerate(all_preds):
            gts = ground_truths[img_idx]
            best_iou = -1.0
            best_gt_idx = -1

            for gt_idx, gt in enumerate(gts):
                if gt_idx in matched_gt[img_idx]:
                    continue
                # If checking class match:
                if gt.get("class_name") != pred_cls and pred_cls != "anomaly" and gt.get("class_name") != "anomaly":
                    continue
                iou = box_iou(np.array(pred_box), np.array(gt["bbox"]))
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_iou >= iou_th and best_gt_idx != -1:
                tp[p_idx] = 1.0
                matched_gt[img_idx].add(best_gt_idx)
            else:
                fp[p_idx] = 1.0

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        recalls = cum_tp / (total_gt + 1e-16)
        precisions = cum_tp / (cum_tp + cum_fp + 1e-16)

        ap = compute_ap_curve(recalls, precisions)
        aps_per_iou.append(ap)

    # Calculate overall metrics at IoU 0.5
    map50 = aps_per_iou[0]
    map50_95 = float(np.mean(aps_per_iou))

    # Single-threshold summary at IoU 0.5 (top confident matches)
    tp_50 = 0
    fp_50 = 0
    fn_50 = 0
    for img_idx in range(len(ground_truths)):
        gts = ground_truths[img_idx]
        preds = predictions[img_idx]
        used_gt = set()
        for p in sorted(preds, key=lambda x: x["confidence"], reverse=True):
            best_iou = 0.0
            best_idx = -1
            for g_i, g in enumerate(gts):
                if g_i in used_gt:
                    continue
                iou = box_iou(np.array(p["bbox"]), np.array(g["bbox"]))
                if iou > best_iou:
                    best_iou = iou
                    best_idx = g_i
            if best_iou >= 0.5 and best_idx != -1:
                tp_50 += 1
                used_gt.add(best_idx)
            else:
                fp_50 += 1
        fn_50 += (len(gts) - len(used_gt))

    precision = tp_50 / (tp_50 + fp_50 + 1e-16) if (tp_50 + fp_50) > 0 else 0.0
    recall = tp_50 / (tp_50 + fn_50 + 1e-16) if (tp_50 + fn_50) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall + 1e-16)

    return {
        "precision": round(float(precision) * 100, 2),
        "recall": round(float(recall) * 100, 2),
        "f1": round(float(f1) * 100, 2),
        "map50": round(float(map50) * 100, 2),
        "map50_95": round(float(map50_95) * 100, 2),
        "true_positives": int(tp_50),
        "false_positives": int(fp_50),
        "false_negatives": int(fn_50),
        "total_ground_truth": int(total_gt),
        "total_predictions": int(total_pred)
    }

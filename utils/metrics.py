"""
评价指标计算模块
计算 mIoU, Precision, Recall, F1-score, mAP 等指标
"""

import numpy as np
import json
import os


def compute_iou_matrix(boxes1, boxes2):
    """计算两组边界框之间的 IoU 矩阵

    Args:
        boxes1: [N, 4] (x1, y1, x2, y2)
        boxes2: [M, 4] (x1, y1, x2, y2)

    Returns:
        iou_matrix: [N, M]
    """
    x1 = np.maximum(boxes1[:, 0:1], boxes2[:, 0:1].T)
    y1 = np.maximum(boxes1[:, 1:2], boxes2[:, 1:2].T)
    x2 = np.minimum(boxes1[:, 2:3], boxes2[:, 2:3].T)
    y2 = np.minimum(boxes1[:, 3:4], boxes2[:, 3:4].T)

    inter = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)

    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    union = area1[:, None] + area2[None, :] - inter
    return inter / (union + 1e-7)


def match_predictions(pred_boxes, pred_classes, pred_scores,
                      gt_boxes, gt_classes, iou_threshold=0.5):
    """将预测框与真实框匹配

    Args:
        pred_boxes: [N, 4]
        pred_classes: [N]
        pred_scores: [N]
        gt_boxes: [M, 4]
        gt_classes: [M]
        iou_threshold: IoU 阈值

    Returns:
        tp: [N] bool 数组，标记每个预测是否为 TP
        matched_ious: [N] 匹配的 IoU 值
    """
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros(len(pred_boxes), dtype=bool), np.zeros(len(pred_boxes))

    # 按置信度降序排序
    sort_idx = np.argsort(-pred_scores)
    pred_boxes = pred_boxes[sort_idx]
    pred_classes = pred_classes[sort_idx]
    pred_scores = pred_scores[sort_idx]

    iou_matrix = compute_iou_matrix(pred_boxes, gt_boxes)

    tp = np.zeros(len(pred_boxes), dtype=bool)
    matched_ious = np.zeros(len(pred_boxes))
    gt_matched = np.zeros(len(gt_boxes), dtype=bool)

    for i in range(len(pred_boxes)):
        # 只考虑同类别的 GT
        same_class_mask = gt_classes == pred_classes[i]
        if not same_class_mask.any():
            continue

        # 找到最大 IoU 的未匹配 GT
        ious = iou_matrix[i].copy()
        ious[~same_class_mask] = 0
        ious[gt_matched] = 0

        best_gt = np.argmax(ious)
        best_iou = ious[best_gt]

        if best_iou >= iou_threshold:
            tp[i] = True
            matched_ious[i] = best_iou
            gt_matched[best_gt] = True

    return tp, matched_ious


def compute_ap(recalls, precisions):
    """计算单个类别的 Average Precision (AP)
    使用 101 点插值法 (COCO style)
    """
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))

    # 单调递减
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    # 101 点插值
    recall_points = np.linspace(0, 1, 101)
    ap = 0
    for r in recall_points:
        prec_at_r = mpre[mrec >= r]
        ap += (prec_at_r[0] if len(prec_at_r) > 0 else 0)
    ap /= 101

    return ap


def compute_miou(matched_ious, tp_mask):
    """计算平均交并比 (mIoU)

    Args:
        matched_ious: 所有匹配到的 IoU 值
        tp_mask: TP 标记

    Returns:
        miou: 平均 IoU
    """
    if tp_mask.sum() == 0:
        return 0.0
    return float(matched_ious[tp_mask].mean())


def compute_f1(precision, recall):
    """计算 F1 分数"""
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_metrics_report(all_predictions, all_ground_truths, nc, class_names=None,
                           iou_thresholds=None):
    """计算完整的评估指标报告

    Args:
        all_predictions: list of dicts, 每张图的预测结果
            [{"boxes": [N,4], "classes": [N], "scores": [N]}, ...]
        all_ground_truths: list of dicts, 每张图的真实标注
            [{"boxes": [M,4], "classes": [M]}, ...]
        nc: 类别数
        class_names: 类别名称列表
        iou_thresholds: IoU 阈值列表，默认 [0.5, 0.55, ..., 0.95]

    Returns:
        metrics: dict 包含所有指标
    """
    if iou_thresholds is None:
        iou_thresholds = np.arange(0.5, 1.0, 0.05)

    if class_names is None:
        class_names = [f"class_{i}" for i in range(nc)]

    # 收集所有 TP/FP/FN
    per_class_stats = {iou_t: {c: {"tp": 0, "fp": 0, "fn": 0, "ious": []}
                                for c in range(nc)}
                       for iou_t in iou_thresholds}

    all_matched_ious = []

    for pred, gt in zip(all_predictions, all_ground_truths):
        pred_boxes = np.array(pred["boxes"]) if len(pred["boxes"]) > 0 else np.zeros((0, 4))
        pred_classes = np.array(pred["classes"])
        pred_scores = np.array(pred["scores"])
        gt_boxes = np.array(gt["boxes"]) if len(gt["boxes"]) > 0 else np.zeros((0, 4))
        gt_classes = np.array(gt["classes"])

        for iou_t in iou_thresholds:
            tp, matched_ious = match_predictions(
                pred_boxes, pred_classes, pred_scores,
                gt_boxes, gt_classes, iou_threshold=iou_t
            )

            if iou_t == 0.5:
                all_matched_ious.extend(matched_ious[tp].tolist())

            for c in range(nc):
                cls_pred_mask = pred_classes == c
                cls_gt_count = (gt_classes == c).sum()
                cls_tp = (tp & cls_pred_mask).sum()
                cls_fp = (~tp & cls_pred_mask).sum()
                cls_fn = cls_gt_count - cls_tp

                per_class_stats[iou_t][c]["tp"] += cls_tp
                per_class_stats[iou_t][c]["fp"] += cls_fp
                per_class_stats[iou_t][c]["fn"] += max(0, cls_fn)

    # 计算各指标 (IoU=0.5)
    iou_05 = iou_thresholds[0]
    precisions = []
    recalls = []
    f1_scores = []
    aps_50 = []
    aps_50_95 = []

    for c in range(nc):
        stats = per_class_stats[iou_05][c]
        tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]

        p = tp / (tp + fp + 1e-7)
        r = tp / (tp + fn + 1e-7)
        f1 = compute_f1(p, r)

        precisions.append(p)
        recalls.append(r)
        f1_scores.append(f1)

        # AP@0.5
        aps_50.append(p * r)  # 简化的 AP 近似

    # mAP@0.5:0.95
    for c in range(nc):
        ap_sum = 0
        for iou_t in iou_thresholds:
            stats = per_class_stats[iou_t][c]
            tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
            p = tp / (tp + fp + 1e-7)
            r = tp / (tp + fn + 1e-7)
            ap_sum += p * r
        aps_50_95.append(ap_sum / len(iou_thresholds))

    # mIoU
    miou = np.mean(all_matched_ious) if all_matched_ious else 0.0

    metrics = {
        "mAP@0.5": float(np.mean(aps_50)),
        "mAP@0.5:0.95": float(np.mean(aps_50_95)),
        "precision": float(np.mean(precisions)),
        "recall": float(np.mean(recalls)),
        "f1_score": float(np.mean(f1_scores)),
        "mIoU": float(miou),
        "per_class": {},
    }

    for c in range(nc):
        metrics["per_class"][class_names[c]] = {
            "precision": float(precisions[c]),
            "recall": float(recalls[c]),
            "f1_score": float(f1_scores[c]),
            "AP@0.5": float(aps_50[c]),
            "AP@0.5:0.95": float(aps_50_95[c]),
        }

    return metrics


def save_metrics(metrics, save_path):
    """保存评估指标到 JSON 文件"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"评估指标已保存: {save_path}")


def print_metrics(metrics):
    """打印评估指标报告"""
    print("\n" + "=" * 60)
    print("            评估指标报告")
    print("=" * 60)
    print(f"  mAP@0.5:       {metrics['mAP@0.5']:.4f}")
    print(f"  mAP@0.5:0.95:  {metrics['mAP@0.5:0.95']:.4f}")
    print(f"  Precision:      {metrics['precision']:.4f}")
    print(f"  Recall:         {metrics['recall']:.4f}")
    print(f"  F1-score:       {metrics['f1_score']:.4f}")
    print(f"  mIoU:           {metrics['mIoU']:.4f}")
    print("-" * 60)
    print(f"  {'类别':<15} {'P':>8} {'R':>8} {'F1':>8} {'AP50':>8}")
    print("-" * 60)
    for name, cls_m in metrics["per_class"].items():
        print(f"  {name:<15} {cls_m['precision']:>8.4f} {cls_m['recall']:>8.4f} "
              f"{cls_m['f1_score']:>8.4f} {cls_m['AP@0.5']:>8.4f}")
    print("=" * 60)

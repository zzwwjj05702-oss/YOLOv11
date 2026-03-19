"""
评估脚本
加载训练好的模型，在测试集上计算所有评估指标并生成可视化报告

使用方法:
    python evaluate.py --weights runs/detect/train/weights/best.pt --data configs/dataset.yaml
"""

import os
import sys
import argparse
import yaml
import json
import numpy as np
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from models.food_yolo import FoodYOLO
from train import FoodDataset, collate_fn, validate, decode_predictions, make_anchors, \
    xywh2xyxy, simple_nms
from utils.metrics import (
    compute_metrics_report, save_metrics, print_metrics,
    match_predictions, compute_miou
)
from utils.visualization import (
    plot_training_curves, plot_confusion_matrix,
    plot_pr_curve, plot_detection_results
)


def evaluate(args):
    """评估模型"""
    # 加载配置
    with open(args.data, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    nc = data_cfg["nc"]
    class_names = list(data_cfg["names"].values()) if isinstance(data_cfg["names"], dict) \
        else data_cfg["names"]

    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 加载模型
    print(f"加载模型: {args.weights}")
    ckpt = torch.load(args.weights, map_location=device, weights_only=False)
    model = FoodYOLO(
        nc=nc,
        backbone_name="efficientnet_b2",
        pretrained=False,
        reg_max=ckpt.get("reg_max", 16),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    model_info = model.get_model_info()
    print(f"模型: {model_info['model_name']}")
    print(f"参数量: {model_info['total_params_M']}")
    print(f"类别数: {nc}")

    # 数据集
    data_path = data_cfg["path"]
    split = args.split
    img_dir = os.path.join(data_path, f"images/{split}")
    lbl_dir = os.path.join(data_path, f"labels/{split}")

    if not os.path.exists(img_dir):
        print(f"目录不存在: {img_dir}, 尝试使用 val 集")
        split = "val"
        img_dir = os.path.join(data_path, data_cfg["val"])
        lbl_dir = img_dir.replace("images", "labels")

    dataset = FoodDataset(img_dir, lbl_dir, args.imgsz, augment=False)
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=4, collate_fn=collate_fn, pin_memory=True,
    )

    # 评估
    print(f"\n在 {split} 集上评估 ({len(dataset)} 张图片)...")
    reg_max = ckpt.get("reg_max", 16)
    metrics = validate(
        model, dataloader, device, nc, reg_max, args.imgsz, class_names,
        conf_threshold=args.conf, iou_threshold=args.iou,
    )

    # 打印指标
    print_metrics(metrics)

    # 保存
    save_dir = args.save_dir or os.path.dirname(args.weights).replace("weights", "evaluate")
    os.makedirs(save_dir, exist_ok=True)

    # 保存指标 JSON
    save_metrics(metrics, os.path.join(save_dir, "metrics.json"))

    # 生成混淆矩阵
    print("\n生成混淆矩阵...")
    confusion_matrix = generate_confusion_matrix(
        model, dataloader, device, nc, reg_max, args.imgsz, class_names,
        conf_threshold=args.conf, iou_threshold=args.iou,
    )
    plot_confusion_matrix(
        confusion_matrix, class_names,
        os.path.join(save_dir, "confusion_matrix.png")
    )

    # 绘制训练曲线 (如果有训练历史)
    history_path = os.path.join(os.path.dirname(args.weights), "..", "training_history.json")
    if os.path.exists(history_path):
        print("生成训练曲线...")
        with open(history_path, "r") as f:
            history = json.load(f)
        plot_training_curves(history, save_dir)

    # 保存可视化检测结果
    print("生成检测结果可视化...")
    visualize_detections(
        model, dataset, device, nc, reg_max, args.imgsz, class_names,
        save_dir=os.path.join(save_dir, "visualizations"),
        num_images=min(args.num_vis, len(dataset)),
        conf_threshold=args.conf,
    )

    print(f"\n评估完成! 结果保存在: {save_dir}")
    return metrics


@torch.no_grad()
def generate_confusion_matrix(model, dataloader, device, nc, reg_max, imgsz,
                              class_names, conf_threshold=0.25, iou_threshold=0.45):
    """生成混淆矩阵"""
    model.eval()
    strides = [8.0, 16.0, 32.0]
    cm = np.zeros((nc, nc), dtype=int)

    for imgs, targets, paths in dataloader:
        imgs = imgs.to(device)
        targets = targets.to(device)

        cls_outputs, reg_outputs = model(imgs)
        pred_boxes, pred_scores, _ = decode_predictions(
            cls_outputs, reg_outputs, strides, reg_max, imgsz
        )

        batch_size = imgs.shape[0]
        for b in range(batch_size):
            b_boxes = pred_boxes[b].cpu().numpy()
            b_scores = pred_scores[b].cpu().numpy()
            max_scores = b_scores.max(axis=1)
            max_classes = b_scores.argmax(axis=1)

            conf_mask = max_scores > conf_threshold
            if conf_mask.sum() > 0:
                filtered_boxes = b_boxes[conf_mask]
                filtered_scores = max_scores[conf_mask]
                filtered_classes = max_classes[conf_mask]
                keep = simple_nms(filtered_boxes, filtered_scores, iou_threshold)
                p_boxes = filtered_boxes[keep]
                p_classes = filtered_classes[keep]
                p_scores = filtered_scores[keep]
            else:
                p_boxes = np.zeros((0, 4))
                p_classes = np.array([])
                p_scores = np.array([])

            # GT
            mask = targets[:, 0] == b
            gt_data = targets[mask].cpu().numpy()
            if len(gt_data) > 0:
                gt_xywh = gt_data[:, 2:6]
                gt_xyxy = np.copy(gt_xywh)
                gt_xyxy[:, 0] = gt_xywh[:, 0] - gt_xywh[:, 2] / 2
                gt_xyxy[:, 1] = gt_xywh[:, 1] - gt_xywh[:, 3] / 2
                gt_xyxy[:, 2] = gt_xywh[:, 0] + gt_xywh[:, 2] / 2
                gt_xyxy[:, 3] = gt_xywh[:, 1] + gt_xywh[:, 3] / 2
                g_classes = gt_data[:, 1].astype(int)
            else:
                gt_xyxy = np.zeros((0, 4))
                g_classes = np.array([], dtype=int)

            # 匹配
            if len(p_boxes) > 0 and len(gt_xyxy) > 0:
                tp, _ = match_predictions(
                    p_boxes, p_classes, p_scores, gt_xyxy, g_classes, iou_threshold
                )
                # 排序还原
                sort_idx = np.argsort(-p_scores)
                for i, idx in enumerate(sort_idx):
                    if tp[i]:
                        pred_c = int(p_classes[idx])
                        # 找到匹配的 GT
                        from utils.metrics import compute_iou_matrix
                        ious = compute_iou_matrix(p_boxes[idx:idx+1], gt_xyxy)
                        same_mask = g_classes == pred_c
                        ious[0, ~same_mask] = 0
                        best_gt = ious[0].argmax()
                        gt_c = int(g_classes[best_gt])
                        cm[gt_c, pred_c] += 1

    return cm


@torch.no_grad()
def visualize_detections(model, dataset, device, nc, reg_max, imgsz,
                         class_names, save_dir, num_images=20, conf_threshold=0.25):
    """可视化检测结果"""
    import cv2
    os.makedirs(save_dir, exist_ok=True)
    model.eval()
    strides = [8.0, 16.0, 32.0]

    indices = np.random.choice(len(dataset), min(num_images, len(dataset)), replace=False)

    for idx in indices:
        img_tensor, targets, img_path = dataset[idx]
        img_input = img_tensor.unsqueeze(0).to(device)

        cls_outputs, reg_outputs = model(img_input)
        pred_boxes, pred_scores, _ = decode_predictions(
            cls_outputs, reg_outputs, strides, reg_max, imgsz
        )

        b_boxes = pred_boxes[0].cpu().numpy()
        b_scores = pred_scores[0].cpu().numpy()
        max_scores = b_scores.max(axis=1)
        max_classes = b_scores.argmax(axis=1)

        conf_mask = max_scores > conf_threshold
        detections = []
        if conf_mask.sum() > 0:
            filtered_boxes = b_boxes[conf_mask]
            filtered_scores = max_scores[conf_mask]
            filtered_classes = max_classes[conf_mask]
            keep = simple_nms(filtered_boxes, filtered_scores, 0.45)
            for k in keep:
                box = filtered_boxes[k] * imgsz
                detections.append({
                    "box": box.tolist(),
                    "class": int(filtered_classes[k]),
                    "score": float(filtered_scores[k]),
                })

        # 绘制
        img_np = (img_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        save_path = os.path.join(save_dir, f"det_{idx:04d}.png")
        plot_detection_results(img_np, detections, class_names, save_path)

    print(f"检测可视化已保存: {save_dir} ({len(indices)} 张)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FoodYOLO 评估脚本")
    parser.add_argument("--weights", type=str, required=True, help="模型权重路径")
    parser.add_argument("--data", type=str, default="configs/dataset.yaml",
                        help="数据集配置文件")
    parser.add_argument("--split", type=str, default="test",
                        help="评估数据集划分 (test/val)")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像尺寸")
    parser.add_argument("--batch_size", type=int, default=8, help="批大小")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值")
    parser.add_argument("--save_dir", type=str, default=None, help="保存目录")
    parser.add_argument("--num_vis", type=int, default=20,
                        help="可视化检测结果的图片数量")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)
    evaluate(args)

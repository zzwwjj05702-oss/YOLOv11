"""
训练入口脚本
使用自定义 FoodYOLO 模型进行食材检测训练

使用方法:
    # 使用示例数据集快速测试
    python train.py --create_sample --epochs 5

    # 使用已有数据集训练
    python train.py --data configs/dataset.yaml --hyp configs/hyp.yaml

    # 恢复训练
    python train.py --resume runs/detect/train/last.pt
"""

import os
import sys
import argparse
import yaml
import json
import time
import math
import numpy as np
from pathlib import Path
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
from PIL import Image

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from models.food_yolo import FoodYOLO
from models.loss import FoodDetectionLoss, wiou_loss, bbox_iou, VarifocalLoss
from utils.callbacks import TrainingCallback
from utils.visualization import plot_training_curves
from utils.metrics import compute_metrics_report, save_metrics, print_metrics


# ===================== 数据集 =====================

class FoodDataset(Dataset):
    """YOLO 格式食材检测数据集

    Args:
        img_dir: 图片目录
        lbl_dir: 标签目录
        imgsz: 图像尺寸
        augment: 是否使用数据增强
    """

    def __init__(self, img_dir, lbl_dir, imgsz=640, augment=False, hyp=None):
        self.img_dir = img_dir
        self.lbl_dir = lbl_dir
        self.imgsz = imgsz
        self.augment = augment
        self.hyp = hyp or {}

        # 收集图片文件
        self.img_files = []
        for f in sorted(os.listdir(img_dir)):
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                self.img_files.append(f)

        if len(self.img_files) == 0:
            raise ValueError(f"数据目录为空: {img_dir}")

        print(f"  加载数据集: {len(self.img_files)} 张图片 | {img_dir}")

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        # 加载图片
        img_name = self.img_files[idx]
        img_path = os.path.join(self.img_dir, img_name)
        img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = img.size

        # 加载标签
        lbl_name = os.path.splitext(img_name)[0] + ".txt"
        lbl_path = os.path.join(self.lbl_dir, lbl_name)
        labels = []
        if os.path.exists(lbl_path):
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = int(parts[0])
                        cx, cy, w, h = map(float, parts[1:5])
                        labels.append([cls_id, cx, cy, w, h])

        # 数据增强
        if self.augment:
            img, labels = self._augment(img, labels)

        # Resize 和归一化
        img = img.resize((self.imgsz, self.imgsz), Image.BILINEAR)
        img_tensor = T.ToTensor()(img)  # [3, H, W], 值域 [0, 1]

        # 构建目标张量: [N, 6] = [batch_idx, cls, cx, cy, w, h]
        if labels:
            targets = torch.tensor(labels, dtype=torch.float32)
        else:
            targets = torch.zeros((0, 5), dtype=torch.float32)

        return img_tensor, targets, img_path

    def _augment(self, img, labels):
        """简单的数据增强"""
        import random
        # 水平翻转
        if random.random() < self.hyp.get("fliplr", 0.5):
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            for i, lbl in enumerate(labels):
                labels[i][1] = 1.0 - lbl[1]  # 翻转 cx

        # HSV 增强
        if any(self.hyp.get(k, 0) > 0 for k in ["hsv_h", "hsv_s", "hsv_v"]):
            img_np = np.array(img)
            import cv2
            hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV).astype(np.float32)
            h_gain = self.hyp.get("hsv_h", 0.015)
            s_gain = self.hyp.get("hsv_s", 0.7)
            v_gain = self.hyp.get("hsv_v", 0.4)
            r = np.random.uniform(-1, 1, 3) * [h_gain, s_gain, v_gain] + 1
            hsv[:, :, 0] = np.clip(hsv[:, :, 0] * r[0], 0, 179)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * r[1], 0, 255)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * r[2], 0, 255)
            img_np = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
            img = Image.fromarray(img_np)

        return img, labels


def collate_fn(batch):
    """自定义 collate 函数，处理不同数量的目标"""
    imgs, targets, paths = zip(*batch)
    imgs = torch.stack(imgs, 0)

    # 为每个目标添加 batch index
    new_targets = []
    for i, t in enumerate(targets):
        if len(t) > 0:
            batch_idx = torch.full((len(t), 1), i, dtype=torch.float32)
            new_targets.append(torch.cat([batch_idx, t], dim=1))  # [N, 6]
    if new_targets:
        targets = torch.cat(new_targets, 0)
    else:
        targets = torch.zeros((0, 6), dtype=torch.float32)

    return imgs, targets, paths


# ===================== 辅助函数 =====================

def xywh2xyxy(x):
    """转换 [cx, cy, w, h] -> [x1, y1, x2, y2]"""
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y


def make_anchors(feat_sizes, strides, device):
    """生成 anchor 点 (anchor-free)

    Args:
        feat_sizes: list of (H, W) 各级特征图尺寸
        strides: list of float 各级步长

    Returns:
        anchor_points: [total_anchors, 2]
        stride_tensor: [total_anchors, 1]
    """
    anchor_points = []
    stride_tensor = []
    for (h, w), stride in zip(feat_sizes, strides):
        sx = torch.arange(w, device=device, dtype=torch.float32) + 0.5
        sy = torch.arange(h, device=device, dtype=torch.float32) + 0.5
        sy, sx = torch.meshgrid(sy, sx, indexing="ij")
        anchor_points.append(torch.stack([sx, sy], dim=-1).reshape(-1, 2))
        stride_tensor.append(torch.full((h * w, 1), stride, device=device))
    return torch.cat(anchor_points), torch.cat(stride_tensor)


def dist2bbox(distance, anchor_points):
    """将距离预测转换为边界框

    Args:
        distance: [N, 4] (左, 上, 右, 下) 距离
        anchor_points: [N, 2] anchor 中心点

    Returns:
        bbox: [N, 4] (x1, y1, x2, y2)
    """
    x1y1 = anchor_points - distance[..., :2]
    x2y2 = anchor_points + distance[..., 2:]
    return torch.cat([x1y1, x2y2], dim=-1)


def decode_predictions(cls_outputs, reg_outputs, strides, reg_max, imgsz):
    """解码模型输出为预测框

    Args:
        cls_outputs: list of [B, nc, Hi, Wi]
        reg_outputs: list of [B, reg_max*4, Hi, Wi]
        strides: [3] 步长
        reg_max: DFL 最大值
        imgsz: 图像尺寸
    """
    device = cls_outputs[0].device
    batch_size = cls_outputs[0].shape[0]
    nc = cls_outputs[0].shape[1]

    feat_sizes = [(c.shape[2], c.shape[3]) for c in cls_outputs]
    anchor_points, stride_tensor = make_anchors(feat_sizes, strides, device)

    # 拼接所有级别的输出
    all_cls = []
    all_reg = []
    for cls_out, reg_out in zip(cls_outputs, reg_outputs):
        B, C, H, W = cls_out.shape
        all_cls.append(cls_out.reshape(B, C, -1).permute(0, 2, 1))  # [B, H*W, nc]
        all_reg.append(reg_out.reshape(B, -1, H * W).permute(0, 2, 1))  # [B, H*W, reg_max*4]

    cls_pred = torch.cat(all_cls, dim=1)  # [B, total_anchors, nc]
    reg_pred = torch.cat(all_reg, dim=1)  # [B, total_anchors, reg_max*4]

    # DFL 解码回归预测
    reg_pred = reg_pred.reshape(batch_size, -1, 4, reg_max)
    reg_pred = reg_pred.softmax(dim=-1)
    dfl_conv = torch.arange(reg_max, device=device, dtype=torch.float32)
    reg_pred = (reg_pred * dfl_conv).sum(dim=-1)  # [B, total_anchors, 4]

    # 转换为 xyxy
    pred_boxes = dist2bbox(reg_pred, anchor_points.unsqueeze(0))
    pred_boxes = pred_boxes * stride_tensor.unsqueeze(0)

    # 归一化到图像尺寸
    pred_boxes = pred_boxes / imgsz

    return pred_boxes, cls_pred.sigmoid(), reg_pred


def simple_nms(boxes, scores, iou_threshold=0.45):
    """简单的 NMS 实现"""
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-7)

        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return keep


# ===================== 训练目标分配 =====================

class SimpleAssigner:
    """简化的目标分配器
    使用 IoU 匹配将 GT 分配给 anchor

    Args:
        nc: 类别数
        topk: 每个 GT 的 top-k 候选数
    """

    def __init__(self, nc, topk=10):
        self.nc = nc
        self.topk = topk

    @torch.no_grad()
    def assign(self, cls_pred, pred_boxes, gt_labels, gt_boxes, anchor_points, stride_tensor):
        """分配目标

        Args:
            cls_pred: [total_anchors, nc] 分类预测
            pred_boxes: [total_anchors, 4] 预测框 (xyxy)
            gt_labels: [M] GT 类别
            gt_boxes: [M, 4] GT 框 (xyxy)
            anchor_points: [total_anchors, 2]
            stride_tensor: [total_anchors, 1]

        Returns:
            target_labels: [total_anchors] 目标类别 (-1 for ignored)
            target_boxes: [total_anchors, 4] 目标框
            target_scores: [total_anchors, nc] IoU-aware 目标分数
            fg_mask: [total_anchors] 前景掩码
        """
        num_anchors = cls_pred.shape[0]
        num_gts = len(gt_labels)
        device = cls_pred.device

        target_labels = torch.full((num_anchors,), -1, dtype=torch.long, device=device)
        target_boxes = torch.zeros((num_anchors, 4), device=device)
        target_scores = torch.zeros((num_anchors, self.nc), device=device)
        fg_mask = torch.zeros(num_anchors, dtype=torch.bool, device=device)

        if num_gts == 0:
            return target_labels, target_boxes, target_scores, fg_mask

        # 计算 IoU
        iou_matrix = self._compute_iou(pred_boxes, gt_boxes)  # [anchors, M]

        # 对每个 GT，选择 top-k 个最大 IoU 的 anchor
        topk = min(self.topk, num_anchors)
        topk_ious, topk_idxs = iou_matrix.topk(topk, dim=0)

        for gt_idx in range(num_gts):
            for k in range(topk):
                anchor_idx = topk_idxs[k, gt_idx]
                iou_val = topk_ious[k, gt_idx]

                if iou_val > 0.01:  # 最低 IoU 阈值
                    # 如果该 anchor 已被分配，选择 IoU 更大的
                    if fg_mask[anchor_idx] and target_scores[anchor_idx].max() > iou_val:
                        continue

                    fg_mask[anchor_idx] = True
                    target_labels[anchor_idx] = gt_labels[gt_idx]
                    target_boxes[anchor_idx] = gt_boxes[gt_idx]
                    target_scores[anchor_idx] = 0
                    target_scores[anchor_idx, gt_labels[gt_idx]] = iou_val

        return target_labels, target_boxes, target_scores, fg_mask

    @staticmethod
    def _compute_iou(boxes1, boxes2):
        """计算 IoU 矩阵"""
        x1 = torch.max(boxes1[:, 0:1], boxes2[:, 0:1].T)
        y1 = torch.max(boxes1[:, 1:2], boxes2[:, 1:2].T)
        x2 = torch.min(boxes1[:, 2:3], boxes2[:, 2:3].T)
        y2 = torch.min(boxes1[:, 3:4], boxes2[:, 3:4].T)
        inter = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)
        area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
        union = area1[:, None] + area2[None, :] - inter
        return inter / (union + 1e-7)


# ===================== 训练循环 =====================

def train_one_epoch(model, dataloader, optimizer, scaler, device, assigner, nc, reg_max,
                    imgsz, loss_fn, epoch, freeze_backbone=False):
    """训练一个 epoch"""
    model.train()

    if freeze_backbone:
        for param in model.backbone.parameters():
            param.requires_grad = False
    else:
        for param in model.backbone.parameters():
            param.requires_grad = True

    total_box_loss = 0
    total_cls_loss = 0
    total_dfl_loss = 0
    num_batches = 0
    strides = [8.0, 16.0, 32.0]

    for batch_idx, (imgs, targets, paths) in enumerate(dataloader):
        imgs = imgs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        with autocast("cuda", enabled=scaler is not None):
            cls_outputs, reg_outputs = model(imgs)

            # 解码预测框 (仅用于框匹配)
            pred_boxes, pred_scores_sigmoid, pred_dist = decode_predictions(
                cls_outputs, reg_outputs, strides, reg_max, imgsz
            )

            # 提取原始 logits 用于分类损失 (避免双重 sigmoid)
            all_cls_logits = []
            for cls_out in cls_outputs:
                B_out, C_out, H_out, W_out = cls_out.shape
                all_cls_logits.append(
                    cls_out.reshape(B_out, C_out, -1).permute(0, 2, 1)
                )
            cls_logits = torch.cat(all_cls_logits, dim=1)  # [B, total_anchors, nc]

            # 计算特征图尺寸和 anchors
            feat_sizes = [(c.shape[2], c.shape[3]) for c in cls_outputs]
            anchor_points, stride_tensor = make_anchors(feat_sizes, strides, device)

            batch_loss = torch.tensor(0.0, device=device)
            batch_box = torch.tensor(0.0, device=device)
            batch_cls = torch.tensor(0.0, device=device)
            batch_dfl = torch.tensor(0.0, device=device)
            batch_size = imgs.shape[0]

            for b in range(batch_size):
                # 获取当前图片的 GT
                mask = targets[:, 0] == b
                gt_data = targets[mask]

                if len(gt_data) > 0:
                    gt_labels = gt_data[:, 1].long()
                    gt_xywh = gt_data[:, 2:6]
                    gt_xyxy = xywh2xyxy(gt_xywh)
                else:
                    gt_labels = torch.zeros(0, dtype=torch.long, device=device)
                    gt_xyxy = torch.zeros((0, 4), device=device)

                # 当前图片的预测
                b_pred_boxes = pred_boxes[b]  # [total_anchors, 4]
                b_pred_scores = pred_scores_sigmoid[b]  # sigmoid 用于 assigner 匹配
                b_cls_logits = cls_logits[b]  # 原始 logits 用于 VFL 损失

                # 目标分配 (使用 sigmoid 得分做 IoU 匹配)
                target_labels, target_boxes, target_scores, fg_mask = assigner.assign(
                    b_pred_scores, b_pred_boxes, gt_labels, gt_xyxy,
                    anchor_points, stride_tensor
                )

                # 分类损失: Varifocal Loss (使用原始 logits, 避免双重 sigmoid)
                target_sum = max(target_scores.sum(), 1)
                cls_loss = loss_fn.varifocal(
                    b_cls_logits, target_scores
                ) / target_sum

                # 边框损失: WIoU
                if fg_mask.sum() > 0:
                    fg_pred = b_pred_boxes[fg_mask]
                    fg_target = target_boxes[fg_mask]
                    fg_iou_weight = target_scores[fg_mask].max(dim=1)[0]
                    wiou_per_sample = wiou_loss(fg_pred, fg_target)
                    box_loss = (wiou_per_sample * fg_iou_weight).sum() / target_sum

                    # DFL 损失
                    b_reg_all = []
                    for reg_out in reg_outputs:
                        B_r, C_r, H_r, W_r = reg_out.shape
                        b_reg_all.append(
                            reg_out[b].reshape(C_r, -1).permute(1, 0)
                        )
                    reg_logits = torch.cat(b_reg_all, dim=0)  # [total_anchors, reg_max*4]
                    fg_reg = reg_logits[fg_mask]  # [num_fg, reg_max*4]

                    # DFL 目标: anchor 到 GT 框的距离 (grid 单位)
                    fg_anchor = anchor_points[fg_mask]  # [num_fg, 2]
                    fg_stride = stride_tensor[fg_mask]  # [num_fg, 1]
                    fg_gt_pixel = fg_target * imgsz  # 归一化 -> 像素
                    fg_anchor_pixel = fg_anchor * fg_stride  # grid -> 像素
                    # 距离: (left, top, right, bottom)
                    dist_left = fg_anchor_pixel[:, 0] - fg_gt_pixel[:, 0]
                    dist_top = fg_anchor_pixel[:, 1] - fg_gt_pixel[:, 1]
                    dist_right = fg_gt_pixel[:, 2] - fg_anchor_pixel[:, 0]
                    dist_bottom = fg_gt_pixel[:, 3] - fg_anchor_pixel[:, 1]
                    dfl_target = torch.stack([dist_left, dist_top, dist_right, dist_bottom], dim=1)
                    dfl_target = dfl_target / fg_stride  # 像素 -> grid 单位
                    dfl_target = dfl_target.clamp(0, reg_max - 1 - 0.01)

                    # DFL loss
                    dfl_pred = fg_reg.view(-1, reg_max)  # [num_fg*4, reg_max]
                    dfl_tgt = dfl_target.view(-1)  # [num_fg*4]
                    tl = dfl_tgt.long()
                    tr = tl + 1
                    wl = tr.float() - dfl_tgt
                    wr = 1.0 - wl
                    dfl_loss_val = (
                        F.cross_entropy(dfl_pred, tl, reduction="none") * wl
                        + F.cross_entropy(dfl_pred, tr, reduction="none") * wr
                    ).mean()
                else:
                    box_loss = torch.tensor(0.0, device=device)
                    dfl_loss_val = torch.tensor(0.0, device=device)

                batch_cls = batch_cls + cls_loss
                batch_box = batch_box + box_loss
                batch_dfl = batch_dfl + dfl_loss_val

            # 平均 batch
            batch_cls = batch_cls / batch_size
            batch_box = batch_box / batch_size
            batch_dfl = batch_dfl / batch_size
            batch_loss = (loss_fn.box_weight * batch_box
                          + loss_fn.cls_weight * batch_cls
                          + loss_fn.dfl_weight * batch_dfl)

        # 反向传播
        if scaler is not None:
            scaler.scale(batch_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

        total_box_loss += batch_box.item()
        total_cls_loss += batch_cls.item()
        total_dfl_loss += batch_dfl.item()
        num_batches += 1

        if (batch_idx + 1) % 10 == 0 or batch_idx == 0:
            print(f"  Batch {batch_idx+1}/{len(dataloader)} | "
                  f"box: {batch_box.item():.4f} | cls: {batch_cls.item():.4f} | "
                  f"dfl: {batch_dfl.item():.4f}")

    return {
        "train_box_loss": total_box_loss / max(num_batches, 1),
        "train_cls_loss": total_cls_loss / max(num_batches, 1),
        "train_dfl_loss": total_dfl_loss / max(num_batches, 1),
    }


@torch.no_grad()
def validate(model, dataloader, device, nc, reg_max, imgsz, class_names,
             conf_threshold=0.25, iou_threshold=0.45):
    """验证模型"""
    model.eval()
    strides = [8.0, 16.0, 32.0]

    all_predictions = []
    all_ground_truths = []
    total_box_loss = 0
    total_cls_loss = 0
    num_batches = 0

    for imgs, targets, paths in dataloader:
        imgs = imgs.to(device)
        targets = targets.to(device)

        cls_outputs, reg_outputs = model(imgs)
        pred_boxes, pred_scores, _ = decode_predictions(
            cls_outputs, reg_outputs, strides, reg_max, imgsz
        )

        batch_size = imgs.shape[0]
        for b in range(batch_size):
            # 预测结果
            b_boxes = pred_boxes[b].cpu().numpy()  # [anchors, 4]
            b_scores = pred_scores[b].cpu().numpy()  # [anchors, nc]

            # 获取每个 anchor 的最大分类得分和类别
            max_scores = b_scores.max(axis=1)  # [anchors]
            max_classes = b_scores.argmax(axis=1)  # [anchors]

            # 置信度过滤
            conf_mask = max_scores > conf_threshold
            if conf_mask.sum() > 0:
                filtered_boxes = b_boxes[conf_mask]
                filtered_scores = max_scores[conf_mask]
                filtered_classes = max_classes[conf_mask]

                # NMS
                keep = simple_nms(filtered_boxes, filtered_scores, iou_threshold)
                pred_result = {
                    "boxes": filtered_boxes[keep].tolist(),
                    "classes": filtered_classes[keep].tolist(),
                    "scores": filtered_scores[keep].tolist(),
                }
            else:
                pred_result = {"boxes": [], "classes": [], "scores": []}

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
                gt_result = {
                    "boxes": gt_xyxy.tolist(),
                    "classes": gt_data[:, 1].astype(int).tolist(),
                }
            else:
                gt_result = {"boxes": [], "classes": []}

            all_predictions.append(pred_result)
            all_ground_truths.append(gt_result)

        num_batches += 1

    # 计算指标
    metrics = compute_metrics_report(all_predictions, all_ground_truths, nc, class_names)
    return metrics


# ===================== 主训练流程 =====================

def train(args):
    """主训练函数"""
    # 加载配置
    with open(args.data, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    with open(args.hyp, "r", encoding="utf-8") as f:
        hyp = yaml.safe_load(f)

    # 覆盖命令行参数
    if args.epochs:
        hyp["epochs"] = args.epochs
    if args.batch_size:
        hyp["batch_size"] = args.batch_size
    if args.imgsz:
        hyp["imgsz"] = args.imgsz

    nc = data_cfg["nc"]
    class_names = list(data_cfg["names"].values()) if isinstance(data_cfg["names"], dict) \
        else data_cfg["names"]
    imgsz = hyp.get("imgsz", 640)
    epochs = hyp.get("epochs", 150)
    batch_size = hyp.get("batch_size", 8)
    reg_max = hyp.get("reg_max", 16)

    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n使用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # 保存目录
    save_dir = args.save_dir
    run_idx = 1
    while os.path.exists(save_dir):
        save_dir = f"{args.save_dir}{run_idx}"
        run_idx += 1
    os.makedirs(save_dir, exist_ok=True)
    weights_dir = os.path.join(save_dir, "weights")
    os.makedirs(weights_dir, exist_ok=True)

    # 数据集
    data_path = data_cfg["path"]
    train_img_dir = os.path.join(data_path, data_cfg["train"])
    train_lbl_dir = train_img_dir.replace("images", "labels")
    val_img_dir = os.path.join(data_path, data_cfg["val"])
    val_lbl_dir = val_img_dir.replace("images", "labels")

    print(f"\n训练集: {train_img_dir}")
    print(f"验证集: {val_img_dir}")

    train_dataset = FoodDataset(train_img_dir, train_lbl_dir, imgsz, augment=True, hyp=hyp)
    val_dataset = FoodDataset(val_img_dir, val_lbl_dir, imgsz, augment=False)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=hyp.get("workers", 4), collate_fn=collate_fn,
        pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=hyp.get("workers", 4), collate_fn=collate_fn,
        pin_memory=True,
    )

    # 模型
    print(f"\n构建模型...")
    model = FoodYOLO(
        nc=nc,
        backbone_name=hyp.get("backbone_name", "efficientnet_b2"),
        pretrained=hyp.get("pretrained", True),
        reg_max=reg_max,
    )

    # 恢复训练
    start_epoch = 1
    if args.resume:
        print(f"恢复训练: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1

    model = model.to(device)
    model_info = model.get_model_info()
    print(f"模型参数量: {model_info['total_params_M']}")

    # 损失函数
    loss_fn = FoodDetectionLoss(
        nc=nc, reg_max=reg_max,
        box_weight=hyp.get("box", 7.5),
        cls_weight=hyp.get("cls", 0.5),
        dfl_weight=hyp.get("dfl", 1.5),
    )

    # 优化器
    optimizer_name = hyp.get("optimizer", "SGD")
    lr0 = hyp.get("lr0", 0.01)
    if optimizer_name == "SGD":
        optimizer = optim.SGD(
            model.parameters(), lr=lr0,
            momentum=hyp.get("momentum", 0.937),
            weight_decay=hyp.get("weight_decay", 5e-4),
            nesterov=True,
        )
    else:
        optimizer = optim.AdamW(
            model.parameters(), lr=lr0 * 0.1,
            weight_decay=hyp.get("weight_decay", 5e-4),
        )

    if args.resume and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    # 学习率调度器
    lrf = hyp.get("lrf", 0.01)
    lf = lambda x: ((1 - math.cos(x * math.pi / epochs)) / 2) * (lrf - 1) + 1
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)

    # 混合精度
    use_amp = hyp.get("amp", True) and device.type == "cuda"
    scaler = GradScaler("cuda") if use_amp else None

    # 目标分配器
    assigner = SimpleAssigner(nc=nc, topk=10)

    # 回调
    callback = TrainingCallback(save_dir, class_names)
    callback.on_train_start()

    # 保存配置
    with open(os.path.join(save_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.dump({"data": data_cfg, "hyp": hyp, "model_info": model_info},
                  f, default_flow_style=False, allow_unicode=True)

    # ===== 训练循环 =====
    best_map = 0
    freeze_epochs = hyp.get("freeze_backbone_epochs", 5)

    for epoch in range(start_epoch, epochs + 1):
        callback.on_epoch_start(epoch)
        freeze_backbone = epoch <= freeze_epochs

        if freeze_backbone:
            print(f"\nEpoch {epoch}/{epochs} [Backbone 冻结]")
        else:
            print(f"\nEpoch {epoch}/{epochs}")

        # Warmup
        if epoch <= hyp.get("warmup_epochs", 3):
            warmup_factor = epoch / hyp.get("warmup_epochs", 3)
            for pg in optimizer.param_groups:
                pg["lr"] = lr0 * warmup_factor

        # 训练
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scaler, device,
            assigner, nc, reg_max, imgsz, loss_fn, epoch, freeze_backbone
        )

        # 验证 (前期使用较低阈值以便观察指标变化)
        val_conf = 0.01 if epoch <= 20 else 0.25
        val_metrics = validate(
            model, val_loader, device, nc, reg_max, imgsz, class_names,
            conf_threshold=val_conf,
        )

        scheduler.step()

        # 合并指标
        epoch_metrics = {
            **train_metrics,
            "val_box_loss": 0,
            "val_cls_loss": 0,
            "val_dfl_loss": 0,
            "mAP50": val_metrics["mAP@0.5"],
            "mAP50_95": val_metrics["mAP@0.5:0.95"],
            "precision": val_metrics["precision"],
            "recall": val_metrics["recall"],
            "f1_score": val_metrics["f1_score"],
            "mIoU": val_metrics["mIoU"],
            "lr": optimizer.param_groups[0]["lr"],
        }

        is_best = callback.on_epoch_end(epoch, epoch_metrics)

        # 保存检查点
        ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_map": best_map,
            "model_info": model_info,
            "nc": nc,
            "class_names": class_names,
        }
        torch.save(ckpt, os.path.join(weights_dir, "last.pt"))
        if is_best:
            best_map = val_metrics["mAP@0.5"]
            ckpt["best_map"] = best_map
            torch.save(ckpt, os.path.join(weights_dir, "best.pt"))

        # 定期保存
        save_period = hyp.get("save_period", 10)
        if epoch % save_period == 0:
            torch.save(ckpt, os.path.join(weights_dir, f"epoch_{epoch}.pt"))

    # 训练结束
    callback.on_train_end()

    # ===== 最终评估 + 完整可视化 =====
    print("\n" + "=" * 60)
    print("  加载最佳模型进行最终评估与可视化")
    print("=" * 60)

    best_ckpt = torch.load(os.path.join(weights_dir, "best.pt"), map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])

    # 1) 计算所有指标 (mIoU / Precision / Recall / F1 / mAP)
    print("\n[1/4] 计算评估指标...")
    final_metrics = validate(model, val_loader, device, nc, reg_max, imgsz, class_names)
    print_metrics(final_metrics)
    save_metrics(final_metrics, os.path.join(save_dir, "metrics.json"))

    # 2) 生成混淆矩阵
    print("\n[2/4] 生成混淆矩阵...")
    try:
        from evaluate import generate_confusion_matrix
        from utils.visualization import plot_confusion_matrix
        cm = generate_confusion_matrix(
            model, val_loader, device, nc, reg_max, imgsz, class_names,
            conf_threshold=0.25, iou_threshold=0.45,
        )
        plot_confusion_matrix(
            cm, class_names,
            os.path.join(save_dir, "confusion_matrix.png"),
        )
    except Exception as e:
        print(f"  混淆矩阵生成失败: {e}")

    # 3) 生成检测结果可视化 (随机抽取验证集样本)
    print("\n[3/4] 生成检测结果可视化...")
    try:
        from evaluate import visualize_detections
        visualize_detections(
            model, val_dataset, device, nc, reg_max, imgsz, class_names,
            save_dir=os.path.join(save_dir, "visualizations"),
            num_images=20, conf_threshold=0.25,
        )
    except Exception as e:
        print(f"  检测可视化生成失败: {e}")

    # 4) 训练曲线已在 callback.on_train_end() 中生成
    print("\n[4/4] 训练曲线已保存")

    # 输出汇总
    print(f"\n{'=' * 60}")
    print(f"  训练完成! 所有结果保存在: {save_dir}")
    print(f"{'=' * 60}")
    print(f"  最佳模型:     {os.path.join(weights_dir, 'best.pt')}")
    print(f"  评估指标:     {os.path.join(save_dir, 'metrics.json')}")
    print(f"  训练日志:     {os.path.join(save_dir, 'training_log.csv')}")
    print(f"  训练曲线:     {os.path.join(save_dir, 'loss_curves.png')}")
    print(f"  mAP 曲线:     {os.path.join(save_dir, 'mAP_curves.png')}")
    print(f"  P/R/F1 曲线:  {os.path.join(save_dir, 'pr_curves.png')}")
    print(f"  混淆矩阵:     {os.path.join(save_dir, 'confusion_matrix.png')}")
    print(f"  检测可视化:   {os.path.join(save_dir, 'visualizations/')}")
    print(f"{'=' * 60}")
    return save_dir


# ===================== 入口 =====================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FoodYOLO 训练脚本")
    parser.add_argument("--data", type=str, default="configs/dataset.yaml",
                        help="数据集配置文件路径")
    parser.add_argument("--hyp", type=str, default="configs/hyp.yaml",
                        help="超参数配置文件路径")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=None, help="批大小")
    parser.add_argument("--imgsz", type=int, default=None, help="输入图像尺寸")
    parser.add_argument("--resume", type=str, default=None, help="恢复训练的检查点路径")
    parser.add_argument("--save_dir", type=str, default="runs/detect/train",
                        help="保存目录")
    parser.add_argument("--create_sample", action="store_true",
                        help="创建示例数据集并训练")
    args = parser.parse_args()

    # 切换到项目根目录
    os.chdir(PROJECT_ROOT)

    if args.create_sample:
        print("创建示例数据集...")
        from data.download_dataset import create_sample_dataset
        create_sample_dataset()

    train(args)

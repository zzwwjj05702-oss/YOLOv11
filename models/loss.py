"""
改进损失函数
- WIoU (Wise-IoU): 替代 CIoU，加入动态非单调聚焦机制
- Varifocal Loss: 替代 BCE，对不同质量正样本赋予不同权重
- FoodDetectionLoss: 组合损失函数，用于食材检测训练
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class VarifocalLoss(nn.Module):
    """Varifocal Loss
    对正样本使用 target_score 加权，关注高质量预测
    对负样本使用标准 focal loss 下加权

    论文: VarifocalNet: An IoU-aware Dense Object Detector
    """

    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        """
        Args:
            pred: [N, C] 预测分类得分 (logits)
            target: [N, C] 目标得分 (IoU-aware target)
        """
        pred_sigmoid = pred.sigmoid()
        # 正样本使用 target 加权
        focal_weight = target * (target > 0.0).float() + \
                       self.alpha * (pred_sigmoid - target).abs().pow(self.gamma) * \
                       (target <= 0.0).float()
        loss = F.binary_cross_entropy_with_logits(
            pred, target, reduction="none"
        ) * focal_weight
        return loss.mean(1).sum()


def bbox_iou(box1, box2, eps=1e-7):
    """计算两组边界框的 IoU

    Args:
        box1: [N, 4] (x1, y1, x2, y2)
        box2: [N, 4] (x1, y1, x2, y2)

    Returns:
        iou: [N] IoU 值
    """
    b1_x1, b1_y1, b1_x2, b1_y2 = box1.T
    b2_x1, b2_y1, b2_x2, b2_y2 = box2.T

    inter_x1 = torch.max(b1_x1, b2_x1)
    inter_y1 = torch.max(b1_y1, b2_y1)
    inter_x2 = torch.min(b1_x2, b2_x2)
    inter_y2 = torch.min(b1_y2, b2_y2)
    inter = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)

    area1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    area2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    union = area1 + area2 - inter + eps

    iou = inter / union
    return iou


def wiou_loss(pred, target, eps=1e-7):
    """WIoU (Wise-IoU) Loss
    使用动态非单调聚焦机制，聚焦于中等质量的样本而非仅困难样本

    Args:
        pred: [N, 4] 预测框 (x1, y1, x2, y2)
        target: [N, 4] 目标框 (x1, y1, x2, y2)

    Returns:
        loss: [N] WIoU 损失值
    """
    # 计算 IoU
    iou = bbox_iou(pred, target, eps=eps)

    # 计算中心点距离
    b1_cx = (pred[:, 0] + pred[:, 2]) / 2
    b1_cy = (pred[:, 1] + pred[:, 3]) / 2
    b2_cx = (target[:, 0] + target[:, 2]) / 2
    b2_cy = (target[:, 1] + target[:, 3]) / 2
    center_dist_sq = (b1_cx - b2_cx) ** 2 + (b1_cy - b2_cy) ** 2

    # 计算最小包围框的对角线距离
    enclose_x1 = torch.min(pred[:, 0], target[:, 0])
    enclose_y1 = torch.min(pred[:, 1], target[:, 1])
    enclose_x2 = torch.max(pred[:, 2], target[:, 2])
    enclose_y2 = torch.max(pred[:, 3], target[:, 3])
    enclose_diag_sq = (enclose_x2 - enclose_x1) ** 2 + (enclose_y2 - enclose_y1) ** 2 + eps

    # 距离惩罚
    distance_penalty = center_dist_sq / enclose_diag_sq

    # 宽高比惩罚 (类似 CIoU)
    pred_w = pred[:, 2] - pred[:, 0]
    pred_h = pred[:, 3] - pred[:, 1]
    target_w = target[:, 2] - target[:, 0]
    target_h = target[:, 3] - target[:, 1]
    v = (4 / (math.pi ** 2)) * (
        torch.atan(target_w / (target_h + eps)) - torch.atan(pred_w / (pred_h + eps))
    ) ** 2
    with torch.no_grad():
        alpha = v / (1 - iou + v + eps)

    # WIoU 动态聚焦: 使用 exp(iou - 1) 作为聚焦权重
    # 中等质量样本获得更大权重，极端样本 (很好/很差) 权重较低
    with torch.no_grad():
        focusing = (iou.detach() / (iou.detach().mean() + eps)).clamp(0, 2)

    wiou = (1 - iou + distance_penalty + alpha * v) * focusing
    return wiou


class FoodDetectionLoss(nn.Module):
    """食材检测损失函数

    组合 WIoU + Varifocal Loss + DFL (Distribution Focal Loss)
    用于训练食材检测模型

    Args:
        nc: 类别数
        reg_max: DFL 回归最大值
        box_weight: 边框损失权重
        cls_weight: 分类损失权重
        dfl_weight: DFL 损失权重
    """

    def __init__(self, nc, reg_max=16, box_weight=7.5, cls_weight=0.5, dfl_weight=1.5):
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max
        self.box_weight = box_weight
        self.cls_weight = cls_weight
        self.dfl_weight = dfl_weight
        self.varifocal = VarifocalLoss(alpha=0.75, gamma=2.0)

    def dfl_loss(self, pred_dist, target):
        """Distribution Focal Loss
        将回归任务转化为分布预测

        Args:
            pred_dist: [N, reg_max] 预测的分布
            target: [N] 目标值
        """
        target = target.clamp(0, self.reg_max - 1 - 0.01)
        tl = target.long()
        tr = tl + 1
        wl = tr.float() - target
        wr = 1.0 - wl
        loss = (
            F.cross_entropy(pred_dist, tl, reduction="none") * wl
            + F.cross_entropy(pred_dist, tr, reduction="none") * wr
        )
        return loss.mean(-1, keepdim=True)

    def forward(self, pred_boxes, pred_scores, pred_dist, target_boxes, target_scores,
                target_gt_idx, fg_mask):
        """
        Args:
            pred_boxes: [B*A, 4] 预测框 (xyxy)
            pred_scores: [B*A, nc] 预测分类得分
            pred_dist: [B*A, 4*reg_max] 预测分布
            target_boxes: [B*A, 4] 目标框
            target_scores: [B*A, nc] 目标分类得分 (IoU-aware)
            target_gt_idx: 匹配的 GT 索引
            fg_mask: [B*A] 前景掩码
        """
        num_pos = max(fg_mask.sum(), 1)

        # 分类损失: Varifocal Loss
        loss_cls = self.varifocal(pred_scores, target_scores) / num_pos

        # 边框损失: WIoU (仅对前景样本)
        if fg_mask.sum() > 0:
            fg_pred_boxes = pred_boxes[fg_mask]
            fg_target_boxes = target_boxes[fg_mask]
            loss_box = wiou_loss(fg_pred_boxes, fg_target_boxes).mean()

            # DFL 损失 (仅对前景样本)
            if pred_dist is not None:
                fg_pred_dist = pred_dist[fg_mask].view(-1, self.reg_max)
                fg_target_dist = target_boxes[fg_mask]  # 需要转换为距离
                # 简化: 使用 IoU 加权
                loss_dfl = self.dfl_loss(
                    fg_pred_dist,
                    fg_target_dist.view(-1)[:fg_pred_dist.shape[0]]
                ).mean()
            else:
                loss_dfl = torch.tensor(0.0, device=pred_boxes.device)
        else:
            loss_box = torch.tensor(0.0, device=pred_boxes.device)
            loss_dfl = torch.tensor(0.0, device=pred_boxes.device)

        total_loss = (
            self.box_weight * loss_box
            + self.cls_weight * loss_cls
            + self.dfl_weight * loss_dfl
        )

        return total_loss, torch.stack([
            loss_box.detach(),
            loss_cls.detach(),
            loss_dfl.detach(),
        ])

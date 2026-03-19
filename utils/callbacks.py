"""
训练回调模块
记录训练过程中的指标、保存检查点、生成可视化
"""

import os
import csv
import json
import time
from collections import defaultdict


class TrainingCallback:
    """训练回调

    功能:
    - 记录每个 epoch 的 loss 和指标到 CSV
    - 保存最佳模型和最新模型
    - 记录训练时间
    - 生成训练曲线

    Args:
        save_dir: 保存目录
        class_names: 类别名称列表
    """

    def __init__(self, save_dir, class_names=None):
        self.save_dir = save_dir
        self.class_names = class_names or []
        os.makedirs(save_dir, exist_ok=True)

        self.history = defaultdict(list)
        self.best_map = 0.0
        self.best_epoch = 0
        self.start_time = None
        self.epoch_start_time = None

        # CSV 文件
        self.csv_path = os.path.join(save_dir, "training_log.csv")
        self.csv_header_written = False

    def on_train_start(self):
        """训练开始"""
        self.start_time = time.time()
        print(f"\n{'='*60}")
        print(f"  训练开始 | 保存目录: {self.save_dir}")
        print(f"{'='*60}\n")

    def on_epoch_start(self, epoch):
        """Epoch 开始"""
        self.epoch_start_time = time.time()

    def on_epoch_end(self, epoch, metrics):
        """Epoch 结束

        Args:
            epoch: 当前 epoch 号
            metrics: dict 包含本 epoch 的所有指标
                {
                    "train_box_loss": float,
                    "train_cls_loss": float,
                    "train_dfl_loss": float,
                    "val_box_loss": float,
                    "val_cls_loss": float,
                    "val_dfl_loss": float,
                    "mAP50": float,
                    "mAP50_95": float,
                    "precision": float,
                    "recall": float,
                    "f1_score": float,
                    "mIoU": float,
                    "lr": float,
                }
        """
        epoch_time = time.time() - self.epoch_start_time

        # 记录历史
        self.history["epochs"].append(epoch)
        for key, value in metrics.items():
            self.history[key].append(value)
        self.history["epoch_time"].append(epoch_time)

        # 写入 CSV
        self._write_csv(epoch, metrics, epoch_time)

        # 检查是否为最佳
        current_map = metrics.get("mAP50", 0)
        is_best = current_map > self.best_map
        if is_best:
            self.best_map = current_map
            self.best_epoch = epoch

        # 打印
        train_loss = (metrics.get("train_box_loss", 0) +
                      metrics.get("train_cls_loss", 0) +
                      metrics.get("train_dfl_loss", 0))
        print(
            f"Epoch {epoch:>4d} | "
            f"Loss: {train_loss:.4f} | "
            f"mAP50: {metrics.get('mAP50', 0):.4f} | "
            f"P: {metrics.get('precision', 0):.4f} | "
            f"R: {metrics.get('recall', 0):.4f} | "
            f"F1: {metrics.get('f1_score', 0):.4f} | "
            f"Time: {epoch_time:.1f}s"
            f"{' *BEST*' if is_best else ''}"
        )

        return is_best

    def on_train_end(self):
        """训练结束"""
        total_time = time.time() - self.start_time
        hours = int(total_time // 3600)
        minutes = int((total_time % 3600) // 60)

        print(f"\n{'='*60}")
        print(f"  训练完成!")
        print(f"  总耗时: {hours}h {minutes}m")
        print(f"  最佳 mAP@0.5: {self.best_map:.4f} (Epoch {self.best_epoch})")
        print(f"  日志: {self.csv_path}")
        print(f"{'='*60}\n")

        # 保存训练历史到 JSON
        history_path = os.path.join(self.save_dir, "training_history.json")
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(dict(self.history), f, indent=2, ensure_ascii=False)

        # 生成训练曲线
        try:
            from utils.visualization import plot_training_curves
            plot_training_curves(dict(self.history), self.save_dir)
        except Exception as e:
            print(f"生成训练曲线失败: {e}")

    def _write_csv(self, epoch, metrics, epoch_time):
        """写入 CSV 日志"""
        row = {"epoch": epoch, **metrics, "epoch_time": epoch_time}

        mode = "a" if self.csv_header_written else "w"
        with open(self.csv_path, mode, newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not self.csv_header_written:
                writer.writeheader()
                self.csv_header_written = True
            writer.writerow(row)

    def get_history(self):
        """获取训练历史"""
        return dict(self.history)

"""
训练可视化模块
生成训练过程的各类曲线图: Loss曲线、mAP曲线、P-R曲线、混淆矩阵等
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 非交互式后端
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 尝试设置中文字体
plt.rcParams["axes.unicode_minus"] = False
try:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
except Exception:
    pass


def plot_training_curves(history, save_dir):
    """绘制训练曲线

    Args:
        history: dict 包含训练历史数据
            {
                "epochs": [1, 2, ...],
                "train_box_loss": [...],
                "train_cls_loss": [...],
                "train_dfl_loss": [...],
                "val_box_loss": [...],
                "val_cls_loss": [...],
                "val_dfl_loss": [...],
                "mAP50": [...],
                "mAP50_95": [...],
                "precision": [...],
                "recall": [...],
                "lr": [...],
            }
        save_dir: 保存目录
    """
    os.makedirs(save_dir, exist_ok=True)
    epochs = history["epochs"]

    # 1. Loss 曲线
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    loss_types = [
        ("box_loss", "Box Loss"),
        ("cls_loss", "Cls Loss"),
        ("dfl_loss", "DFL Loss"),
    ]
    for ax, (key, title) in zip(axes, loss_types):
        train_key = f"train_{key}"
        val_key = f"val_{key}"
        if train_key in history:
            ax.plot(epochs, history[train_key], "b-", label="Train", linewidth=2)
        if val_key in history:
            ax.plot(epochs, history[val_key], "r--", label="Val", linewidth=2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "loss_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # 2. mAP 曲线
    fig, ax = plt.subplots(figsize=(10, 6))
    if "mAP50" in history:
        ax.plot(epochs, history["mAP50"], "b-o", label="mAP@0.5",
                linewidth=2, markersize=3)
    if "mAP50_95" in history:
        ax.plot(epochs, history["mAP50_95"], "r-s", label="mAP@0.5:0.95",
                linewidth=2, markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP")
    ax.set_title("mAP Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.savefig(os.path.join(save_dir, "mAP_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Precision & Recall 曲线
    fig, ax = plt.subplots(figsize=(10, 6))
    if "precision" in history:
        ax.plot(epochs, history["precision"], "g-o", label="Precision",
                linewidth=2, markersize=3)
    if "recall" in history:
        ax.plot(epochs, history["recall"], "m-s", label="Recall",
                linewidth=2, markersize=3)
    if "f1_score" in history:
        ax.plot(epochs, history["f1_score"], "b-^", label="F1-score",
                linewidth=2, markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Value")
    ax.set_title("Precision / Recall / F1")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.savefig(os.path.join(save_dir, "pr_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # 4. 学习率曲线
    if "lr" in history:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(epochs, history["lr"], "k-", linewidth=2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Learning Rate")
        ax.set_title("Learning Rate Schedule")
        ax.grid(True, alpha=0.3)
        plt.savefig(os.path.join(save_dir, "lr_curve.png"), dpi=150, bbox_inches="tight")
        plt.close()

    # 5. 综合指标汇总图
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    plot_items = [
        (axes[0, 0], "train_box_loss", "Box Loss (Train)", "b"),
        (axes[0, 1], "train_cls_loss", "Cls Loss (Train)", "g"),
        (axes[0, 2], "train_dfl_loss", "DFL Loss (Train)", "r"),
        (axes[1, 0], "mAP50", "mAP@0.5", "b"),
        (axes[1, 1], "precision", "Precision", "g"),
        (axes[1, 2], "recall", "Recall", "r"),
    ]
    for ax, key, title, color in plot_items:
        if key in history:
            ax.plot(epochs, history[key], f"{color}-", linewidth=2)
        ax.set_xlabel("Epoch")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    plt.suptitle("Training Summary", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_summary.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"训练曲线已保存到: {save_dir}")


def plot_confusion_matrix(confusion_matrix, class_names, save_path):
    """绘制混淆矩阵热力图

    Args:
        confusion_matrix: [nc, nc] numpy 数组
        class_names: 类别名称列表
        save_path: 保存路径
    """
    try:
        import seaborn as sns
    except ImportError:
        print("seaborn 未安装，跳过混淆矩阵绘制")
        return

    nc = len(class_names)
    fig_size = max(8, nc * 0.5)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    # 归一化
    cm_norm = confusion_matrix.astype(float)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cm_norm = cm_norm / row_sums

    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, square=True, linewidths=0.5,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (Normalized)")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"混淆矩阵已保存: {save_path}")


def plot_pr_curve(precisions_per_class, recalls_per_class, class_names, save_path):
    """绘制各类别的 P-R 曲线

    Args:
        precisions_per_class: dict {class_name: [precisions]}
        recalls_per_class: dict {class_name: [recalls]}
        class_names: 类别名称列表
        save_path: 保存路径
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    colors = plt.cm.tab20(np.linspace(0, 1, len(class_names)))

    for i, name in enumerate(class_names):
        if name in precisions_per_class and name in recalls_per_class:
            ax.plot(
                recalls_per_class[name],
                precisions_per_class[name],
                color=colors[i], linewidth=1.5, label=name,
            )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"P-R 曲线已保存: {save_path}")


def plot_detection_results(image, detections, class_names, save_path=None):
    """在图片上绘制检测结果

    Args:
        image: numpy 数组 [H, W, 3] (BGR or RGB)
        detections: list of dicts [{"box": [x1,y1,x2,y2], "class": int, "score": float}, ...]
        class_names: 类别名称列表
        save_path: 保存路径，None 则显示
    """
    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(image[:, :, ::-1] if image.shape[2] == 3 else image)

    colors = plt.cm.tab20(np.linspace(0, 1, max(20, len(class_names))))

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        cls = det["class"]
        score = det["score"]
        color = colors[cls % len(colors)]

        rect = plt.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=2, edgecolor=color, facecolor="none",
        )
        ax.add_patch(rect)
        label = f"{class_names[cls]} {score:.2f}"
        ax.text(
            x1, y1 - 5, label,
            fontsize=9, color="white",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.8),
        )

    ax.axis("off")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

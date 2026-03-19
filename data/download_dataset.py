"""
数据集下载与准备脚本
从 Roboflow 下载 YOLO 格式的食品检测数据集
也支持手动放置数据集后验证格式

使用方法:
    # 方式1: 自动下载 (需要 Roboflow API key)
    python data/download_dataset.py --api_key YOUR_API_KEY

    # 方式2: 手动放置数据集后验证
    python data/download_dataset.py --verify_only

    # 方式3: 使用示例数据集快速测试
    python data/download_dataset.py --create_sample
"""

import os
import sys
import argparse
import random
import shutil
import yaml
import numpy as np

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "food_dataset")
CONFIG_PATH = os.path.join(PROJECT_ROOT, "configs", "dataset.yaml")


def download_from_roboflow(api_key, workspace="food-detection", project="food-items-detection",
                           version=1):
    """从 Roboflow 下载数据集

    Args:
        api_key: Roboflow API key
        workspace: 工作区名称
        project: 项目名称
        version: 版本号
    """
    try:
        from roboflow import Roboflow
    except ImportError:
        print("正在安装 roboflow...")
        os.system(f"{sys.executable} -m pip install roboflow")
        from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    proj = rf.workspace(workspace).project(project)
    dataset = proj.version(version).download("yolov8", location=DATA_DIR)
    print(f"数据集已下载到: {DATA_DIR}")

    # 更新配置文件
    update_dataset_config(DATA_DIR)
    return dataset


def create_sample_dataset(num_classes=20, num_train=100, num_val=20, num_test=20):
    """创建示例数据集用于快速验证模型流程

    生成随机图片和标注，仅用于测试代码是否能正常运行
    """
    try:
        from PIL import Image
    except ImportError:
        os.system(f"{sys.executable} -m pip install pillow")
        from PIL import Image

    class_names = [
        "apple", "banana", "bread", "broccoli", "carrot",
        "chicken", "corn", "egg", "fish", "grape",
        "lemon", "lettuce", "mushroom", "onion", "orange",
        "pepper", "potato", "rice", "tomato", "watermelon",
    ][:num_classes]

    splits = {"train": num_train, "val": num_val, "test": num_test}

    for split, count in splits.items():
        img_dir = os.path.join(DATA_DIR, "images", split)
        lbl_dir = os.path.join(DATA_DIR, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        for i in range(count):
            # 生成随机彩色图片
            img_array = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            img_path = os.path.join(img_dir, f"{split}_{i:04d}.jpg")
            img.save(img_path, quality=85)

            # 生成随机标注 (1-3 个目标)
            num_objs = random.randint(1, 3)
            lbl_path = os.path.join(lbl_dir, f"{split}_{i:04d}.txt")
            with open(lbl_path, "w") as f:
                for _ in range(num_objs):
                    cls_id = random.randint(0, num_classes - 1)
                    cx = random.uniform(0.1, 0.9)
                    cy = random.uniform(0.1, 0.9)
                    w = random.uniform(0.05, 0.3)
                    h = random.uniform(0.05, 0.3)
                    f.write(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

    # 更新配置文件
    config = {
        "path": DATA_DIR.replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": num_classes,
        "names": {i: name for i, name in enumerate(class_names)},
    }

    os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    print(f"示例数据集已创建:")
    print(f"  - 训练集: {num_train} 张")
    print(f"  - 验证集: {num_val} 张")
    print(f"  - 测试集: {num_test} 张")
    print(f"  - 类别数: {num_classes}")
    print(f"  - 路径: {DATA_DIR}")
    print(f"  - 配置: {CONFIG_PATH}")


def verify_dataset(data_dir):
    """验证数据集格式是否正确"""
    errors = []
    stats = {}

    for split in ["train", "val", "test"]:
        img_dir = os.path.join(data_dir, "images", split)
        lbl_dir = os.path.join(data_dir, "labels", split)

        if not os.path.exists(img_dir):
            errors.append(f"图片目录不存在: {img_dir}")
            continue
        if not os.path.exists(lbl_dir):
            errors.append(f"标签目录不存在: {lbl_dir}")
            continue

        img_files = set()
        for f in os.listdir(img_dir):
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                img_files.add(os.path.splitext(f)[0])

        lbl_files = set()
        for f in os.listdir(lbl_dir):
            if f.endswith(".txt"):
                lbl_files.add(os.path.splitext(f)[0])

        missing_labels = img_files - lbl_files
        missing_images = lbl_files - img_files

        stats[split] = {
            "images": len(img_files),
            "labels": len(lbl_files),
            "missing_labels": len(missing_labels),
            "missing_images": len(missing_images),
        }

        if missing_labels:
            errors.append(f"[{split}] {len(missing_labels)} 张图缺少标签")
        if missing_images:
            errors.append(f"[{split}] {len(missing_images)} 个标签缺少图片")

    print("\n===== 数据集验证报告 =====")
    for split, s in stats.items():
        print(f"\n{split}:")
        print(f"  图片数: {s['images']}")
        print(f"  标签数: {s['labels']}")
        if s["missing_labels"] > 0:
            print(f"  缺少标签: {s['missing_labels']}")
        if s["missing_images"] > 0:
            print(f"  缺少图片: {s['missing_images']}")

    if errors:
        print(f"\n发现 {len(errors)} 个问题:")
        for e in errors:
            print(f"  - {e}")
    else:
        print("\n数据集格式正确!")

    return len(errors) == 0


def update_dataset_config(data_dir):
    """根据数据集内容自动更新 dataset.yaml"""
    # 尝试从标签文件中统计类别
    all_classes = set()
    lbl_dir = os.path.join(data_dir, "labels", "train")
    if os.path.exists(lbl_dir):
        for f in os.listdir(lbl_dir):
            if f.endswith(".txt"):
                with open(os.path.join(lbl_dir, f), "r") as fh:
                    for line in fh:
                        parts = line.strip().split()
                        if parts:
                            all_classes.add(int(parts[0]))

    # 检查是否有 data.yaml (Roboflow 下载的)
    roboflow_yaml = os.path.join(data_dir, "data.yaml")
    if os.path.exists(roboflow_yaml):
        with open(roboflow_yaml, "r", encoding="utf-8") as f:
            rf_config = yaml.safe_load(f)
        nc = rf_config.get("nc", len(all_classes))
        names = rf_config.get("names", {i: f"class_{i}" for i in range(nc)})
    else:
        nc = max(all_classes) + 1 if all_classes else 20
        names = {i: f"class_{i}" for i in range(nc)}

    config = {
        "path": data_dir.replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": nc,
        "names": names,
    }

    os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    print(f"配置文件已更新: {CONFIG_PATH}")
    print(f"  类别数: {nc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="食材数据集下载与准备")
    parser.add_argument("--api_key", type=str, default=None,
                        help="Roboflow API key")
    parser.add_argument("--workspace", type=str, default="food-detection",
                        help="Roboflow 工作区")
    parser.add_argument("--project", type=str, default="food-items-detection",
                        help="Roboflow 项目名")
    parser.add_argument("--version", type=int, default=1,
                        help="数据集版本")
    parser.add_argument("--verify_only", action="store_true",
                        help="仅验证已有数据集")
    parser.add_argument("--create_sample", action="store_true",
                        help="创建示例数据集用于测试")
    args = parser.parse_args()

    if args.create_sample:
        create_sample_dataset()
    elif args.verify_only:
        verify_dataset(DATA_DIR)
    elif args.api_key:
        download_from_roboflow(
            api_key=args.api_key,
            workspace=args.workspace,
            project=args.project,
            version=args.version,
        )
    else:
        print("请选择操作方式:")
        print("  1. 从 Roboflow 下载: python download_dataset.py --api_key YOUR_KEY")
        print("  2. 验证已有数据集:   python download_dataset.py --verify_only")
        print("  3. 创建示例数据集:   python download_dataset.py --create_sample")
        print("\n提示: 你也可以手动将 YOLO 格式数据集放入以下目录:")
        print(f"  {DATA_DIR}")
        print("  目录结构: images/{{train,val,test}}/ 和 labels/{{train,val,test}}/")

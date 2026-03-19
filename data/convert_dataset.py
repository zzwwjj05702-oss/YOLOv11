"""
数据集格式转换脚本
将按文件夹分类的图片数据集转换为 YOLO 目标检测格式

原始格式:
    images/train/{class_name}/image.jpg
    images/val/{class_name}/image.jpg

转换后格式:
    images/train/image.jpg + labels/train/image.txt
    images/val/image.jpg   + labels/val/image.txt
    images/test/image.jpg  + labels/test/image.txt (从 val 中分出)

每个标签文件内容: class_id 0.5 0.5 0.9 0.9 (近全图边界框)
"""

import os
import sys
import shutil
import random
import yaml
from pathlib import Path
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(PROJECT_ROOT, "data", "food_dataset")
CONFIG_PATH = os.path.join(PROJECT_ROOT, "configs", "dataset.yaml")

# 验证集文件夹名到标准名的映射 (修正拼写错误和格式不一致)
VAL_NAME_FIX = {
    "Dragon Fruit": "Dragon_fruit",
    "Spiny Groud": "Spiny Gourd",
}


def get_class_list(train_dir):
    """从训练集文件夹获取标准类别列表"""
    classes = sorted([
        d for d in os.listdir(train_dir)
        if os.path.isdir(os.path.join(train_dir, d))
    ])
    return classes


def normalize_class_name(name, is_val=False):
    """统一类别名称"""
    if is_val and name in VAL_NAME_FIX:
        return VAL_NAME_FIX[name]
    return name


def convert_split(src_dir, dst_img_dir, dst_lbl_dir, class_to_id, is_val=False):
    """转换一个数据集划分

    Args:
        src_dir: 源目录 (images/train 或 images/val, 含子文件夹)
        dst_img_dir: 目标图片目录 (扁平化)
        dst_lbl_dir: 目标标签目录
        class_to_id: 类别名到 ID 的映射
        is_val: 是否为验证集 (需要修正命名)

    Returns:
        count: 转换的图片数量
        skipped: 跳过的图片数量
    """
    os.makedirs(dst_img_dir, exist_ok=True)
    os.makedirs(dst_lbl_dir, exist_ok=True)

    count = 0
    skipped = 0

    for folder_name in sorted(os.listdir(src_dir)):
        folder_path = os.path.join(src_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue

        # 统一类别名
        class_name = normalize_class_name(folder_name, is_val)
        if class_name not in class_to_id:
            print(f"  警告: 类别 '{folder_name}' (标准化为 '{class_name}') 不在类别列表中, 跳过")
            skipped += len(os.listdir(folder_path))
            continue

        class_id = class_to_id[class_name]

        for img_file in sorted(os.listdir(folder_path)):
            if not img_file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                continue

            src_img = os.path.join(folder_path, img_file)

            # 重命名以避免冲突: {class_name}_{original_name}
            safe_class = class_name.replace(" ", "_")
            new_name = f"{safe_class}_{img_file}"
            dst_img = os.path.join(dst_img_dir, new_name)
            lbl_name = os.path.splitext(new_name)[0] + ".txt"
            dst_lbl = os.path.join(dst_lbl_dir, lbl_name)

            # 复制图片
            shutil.copy2(src_img, dst_img)

            # 生成标签: 使用近全图的边界框 (留 5% 边距)
            # 格式: class_id cx cy w h (归一化坐标)
            # 大部分食材图片主体占据大部分区域，用 0.5 0.5 0.9 0.9 作为默认框
            try:
                img = Image.open(src_img)
                w, h = img.size
                # 对于较规整的图片使用稍大的框，对于特殊比例的图片适当缩小
                aspect = max(w, h) / min(w, h)
                if aspect > 2.0:
                    box_w, box_h = 0.85, 0.85
                else:
                    box_w, box_h = 0.9, 0.9
            except Exception:
                box_w, box_h = 0.9, 0.9

            with open(dst_lbl, "w") as f:
                f.write(f"{class_id} 0.5 0.5 {box_w} {box_h}\n")

            count += 1

    return count, skipped


def create_test_split(val_img_dir, val_lbl_dir, test_img_dir, test_lbl_dir, ratio=0.3):
    """从验证集中分出一部分作为测试集

    Args:
        ratio: 从验证集中分出的比例
    """
    os.makedirs(test_img_dir, exist_ok=True)
    os.makedirs(test_lbl_dir, exist_ok=True)

    img_files = [f for f in os.listdir(val_img_dir)
                 if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]

    random.seed(42)
    random.shuffle(img_files)
    n_test = max(1, int(len(img_files) * ratio))
    test_files = img_files[:n_test]

    for img_file in test_files:
        lbl_file = os.path.splitext(img_file)[0] + ".txt"

        shutil.move(
            os.path.join(val_img_dir, img_file),
            os.path.join(test_img_dir, img_file),
        )
        lbl_src = os.path.join(val_lbl_dir, lbl_file)
        if os.path.exists(lbl_src):
            shutil.move(lbl_src, os.path.join(test_lbl_dir, lbl_file))

    return len(test_files)


def update_config(class_names, dataset_dir, config_path):
    """更新 dataset.yaml 配置"""
    config = {
        "path": dataset_dir.replace("\\", "/"),
        "train": "images_yolo/train",
        "val": "images_yolo/val",
        "test": "images_yolo/test",
        "nc": len(class_names),
        "names": {i: name for i, name in enumerate(class_names)},
    }

    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    return config


def main():
    print("=" * 60)
    print("  食材数据集格式转换: 分类格式 -> YOLO 检测格式")
    print("=" * 60)

    train_src = os.path.join(DATASET_DIR, "images", "train")
    val_src = os.path.join(DATASET_DIR, "images", "val")

    if not os.path.exists(train_src):
        print(f"错误: 训练集目录不存在: {train_src}")
        return

    # 1. 获取类别列表
    print("\n[1/5] 扫描类别...")
    class_names = get_class_list(train_src)
    class_to_id = {name: i for i, name in enumerate(class_names)}
    print(f"  共 {len(class_names)} 个类别:")
    for i, name in enumerate(class_names):
        print(f"    {i:>2d}: {name}")

    # 2. 转换目标目录 (使用 images_yolo 避免覆盖原始数据)
    yolo_base = DATASET_DIR
    train_img_dst = os.path.join(yolo_base, "images_yolo", "train")
    train_lbl_dst = os.path.join(yolo_base, "labels_yolo", "train")
    val_img_dst = os.path.join(yolo_base, "images_yolo", "val")
    val_lbl_dst = os.path.join(yolo_base, "labels_yolo", "val")
    test_img_dst = os.path.join(yolo_base, "images_yolo", "test")
    test_lbl_dst = os.path.join(yolo_base, "labels_yolo", "test")

    # 清理旧的转换结果
    for d in [train_img_dst, train_lbl_dst, val_img_dst, val_lbl_dst,
              test_img_dst, test_lbl_dst]:
        if os.path.exists(d):
            shutil.rmtree(d)

    # 3. 转换训练集
    print("\n[2/5] 转换训练集...")
    train_count, train_skip = convert_split(
        train_src, train_img_dst, train_lbl_dst, class_to_id, is_val=False
    )
    print(f"  训练集: {train_count} 张图片转换完成, {train_skip} 张跳过")

    # 4. 转换验证集
    print("\n[3/5] 转换验证集...")
    val_count, val_skip = convert_split(
        val_src, val_img_dst, val_lbl_dst, class_to_id, is_val=True
    )
    print(f"  验证集: {val_count} 张图片转换完成, {val_skip} 张跳过")

    # 5. 从验证集分出测试集
    print("\n[4/5] 创建测试集 (从验证集分出 30%)...")
    test_count = create_test_split(
        val_img_dst, val_lbl_dst, test_img_dst, test_lbl_dst, ratio=0.3
    )
    val_final = val_count - test_count
    print(f"  测试集: {test_count} 张")
    print(f"  验证集 (最终): {val_final} 张")

    # 6. 更新配置
    print("\n[5/5] 更新配置文件...")
    config = update_config(class_names, yolo_base, CONFIG_PATH)
    print(f"  配置已写入: {CONFIG_PATH}")
    print(f"  nc={config['nc']}, train={config['train']}, val={config['val']}")

    # 汇总
    print("\n" + "=" * 60)
    print("  转换完成!")
    print("=" * 60)
    print(f"  类别数:   {len(class_names)}")
    print(f"  训练集:   {train_count} 张")
    print(f"  验证集:   {val_final} 张")
    print(f"  测试集:   {test_count} 张")
    print(f"  总计:     {train_count + val_final + test_count} 张")
    print(f"\n  YOLO 图片: {os.path.join(yolo_base, 'images_yolo')}")
    print(f"  YOLO 标签: {os.path.join(yolo_base, 'labels_yolo')}")
    print(f"  配置文件:  {CONFIG_PATH}")
    print(f"\n  下一步: python train.py --data configs/dataset.yaml")


if __name__ == "__main__":
    main()

"""
单图推理脚本
加载训练好的模型对单张图片或目录进行推理

使用方法:
    python predict.py --weights runs/detect/train/weights/best.pt --source test.jpg
    python predict.py --weights runs/detect/train/weights/best.pt --source images/
"""

import os
import sys
import argparse
import yaml
import numpy as np
import cv2
from pathlib import Path

import torch

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from models.food_yolo import FoodYOLO
from train import decode_predictions, simple_nms


def load_model(weights_path, device):
    """加载模型"""
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    nc = ckpt.get("nc", 20)
    class_names = ckpt.get("class_names", [f"class_{i}" for i in range(nc)])
    reg_max = ckpt.get("reg_max", 16)

    model = FoodYOLO(nc=nc, backbone_name="efficientnet_b2", pretrained=False,
                     reg_max=reg_max)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    return model, class_names, nc, reg_max


def preprocess(image, imgsz=640):
    """图片预处理"""
    h, w = image.shape[:2]
    # Letterbox resize
    scale = min(imgsz / h, imgsz / w)
    nh, nw = int(h * scale), int(w * scale)
    image_resized = cv2.resize(image, (nw, nh))

    # 填充
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    top = (imgsz - nh) // 2
    left = (imgsz - nw) // 2
    canvas[top:top+nh, left:left+nw] = image_resized

    # 转为张量
    img_tensor = torch.from_numpy(canvas).float() / 255.0
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]

    return img_tensor, scale, top, left


def postprocess(pred_boxes, pred_scores, scale, top, left, imgsz,
                conf_threshold=0.25, iou_threshold=0.45):
    """后处理: NMS + 坐标还原"""
    b_boxes = pred_boxes[0].cpu().numpy()
    b_scores = pred_scores[0].cpu().numpy()
    max_scores = b_scores.max(axis=1)
    max_classes = b_scores.argmax(axis=1)

    # 置信度过滤
    conf_mask = max_scores > conf_threshold
    detections = []

    if conf_mask.sum() > 0:
        filtered_boxes = b_boxes[conf_mask] * imgsz
        filtered_scores = max_scores[conf_mask]
        filtered_classes = max_classes[conf_mask]

        # NMS
        keep = simple_nms(filtered_boxes, filtered_scores, iou_threshold)

        for k in keep:
            x1, y1, x2, y2 = filtered_boxes[k]
            # 还原到原始图像坐标
            x1 = (x1 - left) / scale
            y1 = (y1 - top) / scale
            x2 = (x2 - left) / scale
            y2 = (y2 - top) / scale

            detections.append({
                "box": [float(x1), float(y1), float(x2), float(y2)],
                "class": int(filtered_classes[k]),
                "score": float(filtered_scores[k]),
            })

    return detections


def draw_detections(image, detections, class_names):
    """在图片上绘制检测结果"""
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
        (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128),
        (255, 128, 0), (255, 0, 128), (128, 255, 0), (0, 255, 128),
        (128, 0, 255), (0, 128, 255), (255, 128, 128), (128, 255, 128),
    ]

    result = image.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["box"]]
        cls = det["class"]
        score = det["score"]
        color = colors[cls % len(colors)]

        # 绘制框
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)

        # 绘制标签
        label = f"{class_names[cls]} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(result, (x1, y1 - th - 8), (x1 + tw, y1), color, -1)
        cv2.putText(result, label, (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    return result


@torch.no_grad()
def predict(args):
    """推理入口"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 加载模型
    model, class_names, nc, reg_max = load_model(args.weights, device)
    print(f"模型已加载 | 类别数: {nc}")

    strides = [8.0, 16.0, 32.0]
    imgsz = args.imgsz

    # 确定输入来源
    source = args.source
    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)

    if os.path.isfile(source):
        image_paths = [source]
    elif os.path.isdir(source):
        image_paths = []
        for f in sorted(os.listdir(source)):
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                image_paths.append(os.path.join(source, f))
    else:
        print(f"无效的输入来源: {source}")
        return

    print(f"共 {len(image_paths)} 张图片待检测\n")

    for img_path in image_paths:
        # 读取图片
        image = cv2.imread(img_path)
        if image is None:
            print(f"无法读取: {img_path}")
            continue

        # 预处理
        img_tensor, scale, top, left = preprocess(image, imgsz)
        img_tensor = img_tensor.to(device)

        # 推理
        import time
        t0 = time.time()
        cls_outputs, reg_outputs = model(img_tensor)
        pred_boxes, pred_scores, _ = decode_predictions(
            cls_outputs, reg_outputs, strides, reg_max, imgsz
        )
        inference_time = (time.time() - t0) * 1000

        # 后处理
        detections = postprocess(
            pred_boxes, pred_scores, scale, top, left, imgsz,
            conf_threshold=args.conf, iou_threshold=args.iou,
        )

        # 打印结果
        filename = os.path.basename(img_path)
        print(f"{filename}: {len(detections)} 个目标 ({inference_time:.1f}ms)")
        for det in detections:
            cls_name = class_names[det["class"]]
            print(f"  - {cls_name}: {det['score']:.3f} | "
                  f"[{det['box'][0]:.0f}, {det['box'][1]:.0f}, "
                  f"{det['box'][2]:.0f}, {det['box'][3]:.0f}]")

        # 绘制并保存
        result_img = draw_detections(image, detections, class_names)
        save_path = os.path.join(save_dir, f"result_{filename}")
        cv2.imwrite(save_path, result_img)

    print(f"\n推理完成! 结果保存在: {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FoodYOLO 推理脚本")
    parser.add_argument("--weights", type=str, required=True, help="模型权重路径")
    parser.add_argument("--source", type=str, required=True,
                        help="输入图片路径或目录")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像尺寸")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值")
    parser.add_argument("--save_dir", type=str, default="runs/detect/predict",
                        help="保存目录")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)
    predict(args)

"""
检测服务封装
单例模式加载模型，提供统一的推理接口
"""

import os
import sys
import time
import cv2
import numpy as np
import base64
from io import BytesIO
from PIL import Image

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from models.food_yolo import FoodYOLO
from predict import preprocess, postprocess, draw_detections, load_model
from train import decode_predictions


class FoodDetector:
    """食材检测服务

    单例模式，加载模型一次，多次推理复用

    Args:
        weights_path: 模型权重路径
        device: 推理设备 ('cuda' or 'cpu')
        conf_threshold: 置信度阈值
        iou_threshold: NMS IoU 阈值
        imgsz: 输入图像尺寸
    """

    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, weights_path=None, device=None, conf_threshold=0.25,
                 iou_threshold=0.45, imgsz=640):
        if hasattr(self, "_initialized") and self._initialized:
            return
        self._initialized = True

        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.strides = [8.0, 16.0, 32.0]

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = None
        self.class_names = []
        self.nc = 0
        self.reg_max = 16

        if weights_path and os.path.exists(weights_path):
            self.load(weights_path)

    def load(self, weights_path):
        """加载模型权重"""
        print(f"加载模型: {weights_path}")
        self.model, self.class_names, self.nc, self.reg_max = load_model(
            weights_path, self.device
        )
        print(f"模型已加载 | 类别数: {self.nc} | 设备: {self.device}")

    def is_loaded(self):
        """检查模型是否已加载"""
        return self.model is not None

    @torch.no_grad()
    def detect(self, image, conf_threshold=None, iou_threshold=None):
        """检测图片中的食材

        Args:
            image: numpy 数组 [H, W, 3] (BGR)
            conf_threshold: 置信度阈值 (None 使用默认值)
            iou_threshold: NMS 阈值 (None 使用默认值)

        Returns:
            detections: list of dicts
                [{"class": str, "class_id": int, "score": float,
                  "box": [x1, y1, x2, y2]}, ...]
            annotated_image: numpy 数组，绘制了检测框的图片
            inference_time_ms: 推理时间 (毫秒)
        """
        if not self.is_loaded():
            raise RuntimeError("模型未加载，请先调用 load() 方法")

        conf = conf_threshold or self.conf_threshold
        iou = iou_threshold or self.iou_threshold

        # 预处理
        img_tensor, scale, top, left = preprocess(image, self.imgsz)
        img_tensor = img_tensor.to(self.device)

        # 推理
        t0 = time.time()
        cls_outputs, reg_outputs = self.model(img_tensor)
        pred_boxes, pred_scores, _ = decode_predictions(
            cls_outputs, reg_outputs, self.strides, self.reg_max, self.imgsz
        )
        inference_time = (time.time() - t0) * 1000

        # 后处理
        raw_detections = postprocess(
            pred_boxes, pred_scores, scale, top, left, self.imgsz,
            conf_threshold=conf, iou_threshold=iou,
        )

        # 格式化结果
        detections = []
        for det in raw_detections:
            detections.append({
                "class": self.class_names[det["class"]],
                "class_id": det["class"],
                "score": round(det["score"], 4),
                "box": [round(v, 1) for v in det["box"]],
            })

        # 绘制结果
        annotated = draw_detections(image, raw_detections, self.class_names)

        return detections, annotated, inference_time

    def detect_from_base64(self, img_b64, conf_threshold=None, iou_threshold=None):
        """从 base64 编码的图片进行检测

        Args:
            img_b64: base64 编码的图片字符串

        Returns:
            同 detect() 方法
        """
        # 解码 base64
        img_data = base64.b64decode(img_b64)
        img_array = np.frombuffer(img_data, dtype=np.uint8)
        image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if image is None:
            raise ValueError("无法解码图片")

        return self.detect(image, conf_threshold, iou_threshold)

    @staticmethod
    def image_to_base64(image):
        """将 numpy 图片编码为 base64"""
        _, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buffer).decode("utf-8")

    def get_model_info(self):
        """获取模型信息"""
        if not self.is_loaded():
            return {"status": "not_loaded"}
        info = self.model.get_model_info()
        info["class_names"] = self.class_names
        info["device"] = str(self.device)
        return info

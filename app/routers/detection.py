"""
检测 API 路由
提供图片检测和摄像头实时检测的 API 接口
"""

import os
import cv2
import json
import base64
import asyncio
import numpy as np
from io import BytesIO

from fastapi import APIRouter, UploadFile, File, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import JSONResponse

from app.services.detector import FoodDetector

router = APIRouter()


def get_detector() -> FoodDetector:
    """获取检测器单例"""
    return FoodDetector()


@router.post("/api/detect/image")
async def detect_image(file: UploadFile = File(...), conf: float = 0.25, iou: float = 0.45):
    """图片检测接口

    上传一张图片，返回检测结果和标注后的图片

    Args:
        file: 上传的图片文件
        conf: 置信度阈值
        iou: NMS IoU 阈值
    """
    detector = get_detector()
    if not detector.is_loaded():
        raise HTTPException(status_code=503, detail="模型未加载")

    # 读取上传的图片
    contents = await file.read()
    img_array = np.frombuffer(contents, dtype=np.uint8)
    image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="无法解析上传的图片")

    # 检测
    detections, annotated, inference_time = detector.detect(image, conf, iou)

    # 编码结果图片为 base64
    result_b64 = detector.image_to_base64(annotated)

    return JSONResponse({
        "success": True,
        "detections": detections,
        "result_image": result_b64,
        "inference_time_ms": round(inference_time, 2),
        "image_size": {"width": image.shape[1], "height": image.shape[0]},
        "num_detections": len(detections),
    })


@router.get("/api/model/info")
async def model_info():
    """获取模型信息"""
    detector = get_detector()
    info = detector.get_model_info()
    return JSONResponse({"success": True, "model_info": info})


@router.get("/api/classes")
async def get_classes():
    """获取支持的检测类别"""
    detector = get_detector()
    if not detector.is_loaded():
        raise HTTPException(status_code=503, detail="模型未加载")
    return JSONResponse({
        "success": True,
        "classes": detector.class_names,
        "num_classes": detector.nc,
    })


@router.websocket("/ws/camera")
async def camera_websocket(websocket: WebSocket):
    """实时摄像头检测 WebSocket

    协议:
    - 客户端发送: base64 编码的 JPEG 帧
    - 服务端返回: JSON {"detections": [...], "result_image": "base64...", "fps": float}
    """
    await websocket.accept()
    detector = get_detector()

    if not detector.is_loaded():
        await websocket.send_json({"error": "模型未加载"})
        await websocket.close()
        return

    print("WebSocket 客户端已连接 - 实时检测模式")

    try:
        while True:
            # 接收帧数据
            data = await websocket.receive_text()

            try:
                msg = json.loads(data)
                img_b64 = msg.get("frame", data)
                conf = msg.get("conf", 0.25)
                iou = msg.get("iou", 0.45)
            except (json.JSONDecodeError, AttributeError):
                img_b64 = data
                conf, iou = 0.25, 0.45

            try:
                # 检测
                detections, annotated, inference_time = detector.detect_from_base64(
                    img_b64, conf, iou
                )

                # 编码结果
                result_b64 = detector.image_to_base64(annotated)
                fps = 1000.0 / max(inference_time, 1)

                await websocket.send_json({
                    "detections": detections,
                    "result_image": result_b64,
                    "inference_time_ms": round(inference_time, 2),
                    "fps": round(fps, 1),
                    "num_detections": len(detections),
                })
            except Exception as e:
                await websocket.send_json({"error": str(e)})

    except WebSocketDisconnect:
        print("WebSocket 客户端已断开")
    except Exception as e:
        print(f"WebSocket 错误: {e}")
        try:
            await websocket.close()
        except Exception:
            pass

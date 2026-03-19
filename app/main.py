"""
FastAPI 应用入口
食材智能识别系统 Web 服务

启动方式:
    python -m app.main
    # 或
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

import os
import sys
import argparse

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from fastapi.responses import HTMLResponse

# 项目路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

APP_DIR = os.path.dirname(os.path.abspath(__file__))

# 创建 FastAPI 应用
app = FastAPI(
    title="食材智能识别系统",
    description="基于 YOLOv11 改进的食材检测 API，支持图片上传和实时摄像头检测",
    version="1.0.0",
)

# 静态文件和模板
app.mount("/static", StaticFiles(directory=os.path.join(APP_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(APP_DIR, "templates"))

# 注册路由
from app.routers.detection import router as detection_router
app.include_router(detection_router)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """主页"""
    return templates.TemplateResponse("index.html", {"request": request})


@app.on_event("startup")
async def startup_event():
    """应用启动时加载模型"""
    from app.services.detector import FoodDetector

    # 搜索可用的模型权重
    weights_candidates = [
        os.path.join(PROJECT_ROOT, "runs", "detect", "train", "weights", "best.pt"),
        os.path.join(PROJECT_ROOT, "runs", "detect", "train1", "weights", "best.pt"),
        os.path.join(PROJECT_ROOT, "weights", "best.pt"),
        os.path.join(PROJECT_ROOT, "best.pt"),
    ]

    # 也搜索 runs 目录下所有训练结果
    runs_dir = os.path.join(PROJECT_ROOT, "runs", "detect")
    if os.path.exists(runs_dir):
        for d in sorted(os.listdir(runs_dir), reverse=True):
            candidate = os.path.join(runs_dir, d, "weights", "best.pt")
            if candidate not in weights_candidates:
                weights_candidates.append(candidate)

    weights_path = None
    for path in weights_candidates:
        if os.path.exists(path):
            weights_path = path
            break

    if weights_path:
        detector = FoodDetector(weights_path=weights_path)
        print(f"模型已加载: {weights_path}")
    else:
        print("警告: 未找到模型权重文件，请先训练模型或将 best.pt 放入 weights/ 目录")
        print("搜索的路径:")
        for p in weights_candidates[:5]:
            print(f"  - {p}")
        # 仍然创建实例，但不加载模型
        FoodDetector()


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--weights", type=str, default=None, help="模型权重路径")
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    # 如果指定了权重路径，预先加载
    if args.weights:
        from app.services.detector import FoodDetector
        FoodDetector(weights_path=args.weights)

    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )

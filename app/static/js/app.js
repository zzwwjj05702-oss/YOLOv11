/**
 * 食材智能识别系统 - 前端交互逻辑
 * 支持图片上传检测和实时摄像头检测
 */

// ===================== 状态管理 =====================
let currentTab = 'image';
let selectedFile = null;
let cameraStream = null;
let websocket = null;
let cameraActive = false;
let sendInterval = null;

// ===================== 初始化 =====================
document.addEventListener('DOMContentLoaded', () => {
    checkModelStatus();
});

async function checkModelStatus() {
    try {
        const resp = await fetch('/api/model/info');
        const data = await resp.json();
        if (data.success && data.model_info.status !== 'not_loaded') {
            document.getElementById('status-dot').className = 'w-2 h-2 rounded-full bg-green-400';
            document.getElementById('status-text').textContent =
                `${data.model_info.total_params_M} | ${data.model_info.device}`;
            document.getElementById('model-params').textContent = data.model_info.total_params_M;
        } else {
            document.getElementById('status-dot').className = 'w-2 h-2 rounded-full bg-red-400';
            document.getElementById('status-text').textContent = '模型未加载';
        }
    } catch (e) {
        document.getElementById('status-dot').className = 'w-2 h-2 rounded-full bg-red-400';
        document.getElementById('status-text').textContent = '连接失败';
    }
}

// ===================== Tab 切换 =====================
function switchTab(tab) {
    currentTab = tab;
    document.getElementById('panel-image').classList.toggle('hidden', tab !== 'image');
    document.getElementById('panel-camera').classList.toggle('hidden', tab !== 'camera');

    // 更新 tab 样式
    document.getElementById('tab-image').className =
        `tab-btn flex-1 py-2.5 px-4 rounded-lg text-sm font-medium transition-all ${
            tab === 'image' ? 'bg-white text-emerald-700 shadow-sm' : 'text-gray-600 hover:text-gray-800'
        }`;
    document.getElementById('tab-camera').className =
        `tab-btn flex-1 py-2.5 px-4 rounded-lg text-sm font-medium transition-all ${
            tab === 'camera' ? 'bg-white text-emerald-700 shadow-sm' : 'text-gray-600 hover:text-gray-800'
        }`;

    // 切走时停止摄像头
    if (tab !== 'camera' && cameraActive) {
        stopCamera();
    }
}

// ===================== 滑块更新 =====================
function updateSliderLabel(type) {
    if (type === 'conf') {
        document.getElementById('conf-value').textContent =
            parseFloat(document.getElementById('conf-slider').value).toFixed(2);
    } else if (type === 'iou') {
        document.getElementById('iou-value').textContent =
            parseFloat(document.getElementById('iou-slider').value).toFixed(2);
    } else if (type === 'camera-conf') {
        document.getElementById('camera-conf-value').textContent =
            parseFloat(document.getElementById('camera-conf-slider').value).toFixed(2);
    }
}

// ===================== 文件上传 =====================
function handleDrop(event) {
    event.preventDefault();
    event.currentTarget.classList.remove('border-emerald-500', 'bg-emerald-50');
    const files = event.dataTransfer.files;
    if (files.length > 0 && files[0].type.startsWith('image/')) {
        setSelectedFile(files[0]);
    }
}

function handleFileSelect(event) {
    const files = event.target.files;
    if (files.length > 0) {
        setSelectedFile(files[0]);
    }
}

function setSelectedFile(file) {
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
        document.getElementById('result-image').src = e.target.result;
        document.getElementById('result-container').classList.remove('hidden');
        document.getElementById('upload-area').classList.add('hidden');
    };
    reader.readAsDataURL(file);
    document.getElementById('detect-btn').disabled = false;
}

// ===================== 图片检测 =====================
async function detectImage() {
    if (!selectedFile) return;

    const btn = document.getElementById('detect-btn');
    const overlay = document.getElementById('loading-overlay');
    btn.disabled = true;
    btn.textContent = '检测中...';
    overlay.classList.remove('hidden');

    const conf = parseFloat(document.getElementById('conf-slider').value);
    const iou = parseFloat(document.getElementById('iou-slider').value);

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
        const resp = await fetch(`/api/detect/image?conf=${conf}&iou=${iou}`, {
            method: 'POST',
            body: formData,
        });
        const data = await resp.json();

        if (data.success) {
            // 显示结果图片
            document.getElementById('result-image').src = 'data:image/jpeg;base64,' + data.result_image;

            // 显示检测信息
            document.getElementById('inference-info').classList.remove('hidden');
            document.getElementById('det-count').textContent = data.num_detections;
            document.getElementById('det-time').textContent = data.inference_time_ms;

            // 显示检测列表
            document.getElementById('detections-panel').classList.remove('hidden');
            renderDetections(data.detections, 'detections-list');
        } else {
            alert('检测失败: ' + (data.detail || '未知错误'));
        }
    } catch (e) {
        alert('请求失败: ' + e.message);
    } finally {
        btn.disabled = false;
        btn.textContent = '开始检测';
        overlay.classList.add('hidden');
    }
}

// ===================== 渲染检测结果 =====================
const COLORS = [
    '#ef4444', '#f97316', '#eab308', '#22c55e', '#14b8a6',
    '#3b82f6', '#8b5cf6', '#ec4899', '#f43f5e', '#06b6d4',
    '#84cc16', '#a855f7', '#e11d48', '#0ea5e9', '#65a30d',
    '#d946ef', '#f59e0b', '#10b981', '#6366f1', '#f472b6',
];

function renderDetections(detections, containerId) {
    const container = document.getElementById(containerId);

    if (detections.length === 0) {
        container.innerHTML = '<p class="text-gray-400 text-sm text-center py-4">未检测到食材</p>';
        return;
    }

    container.innerHTML = detections.map((det, i) => {
        const color = COLORS[det.class_id % COLORS.length];
        const pct = Math.round(det.score * 100);
        return `
            <div class="detection-item flex items-center space-x-3 p-2.5 rounded-lg bg-gray-50
                        hover:bg-gray-100 transition-colors" style="animation-delay: ${i * 50}ms">
                <div class="w-3 h-3 rounded-full flex-shrink-0" style="background: ${color}"></div>
                <div class="flex-1 min-w-0">
                    <div class="flex items-center justify-between">
                        <span class="text-sm font-medium text-gray-800 truncate">${det.class}</span>
                        <span class="text-xs font-mono text-gray-500 ml-2">${pct}%</span>
                    </div>
                    <div class="w-full bg-gray-200 rounded-full mt-1">
                        <div class="confidence-bar rounded-full" style="width: ${pct}%; background: ${color}"></div>
                    </div>
                </div>
            </div>
        `;
    }).join('');
}

// ===================== 摄像头检测 =====================
async function startCamera() {
    try {
        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: { width: 640, height: 480, facingMode: 'environment' }
        });

        const video = document.getElementById('camera-video');
        video.srcObject = cameraStream;
        video.classList.remove('hidden');
        document.getElementById('camera-placeholder').classList.add('hidden');
        document.getElementById('camera-result').classList.remove('hidden');

        document.getElementById('camera-start-btn').classList.add('hidden');
        document.getElementById('camera-stop-btn').classList.remove('hidden');

        cameraActive = true;

        // 等待视频就绪
        await video.play();

        // 建立 WebSocket 连接
        const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        websocket = new WebSocket(`${wsProtocol}//${window.location.host}/ws/camera`);

        websocket.onopen = () => {
            console.log('WebSocket 已连接');
            // 定时发送帧
            const canvas = document.getElementById('camera-canvas');
            canvas.width = 640;
            canvas.height = 480;
            const ctx = canvas.getContext('2d');

            sendInterval = setInterval(() => {
                if (!cameraActive || websocket.readyState !== WebSocket.OPEN) return;

                ctx.drawImage(video, 0, 0, 640, 480);
                const dataUrl = canvas.toDataURL('image/jpeg', 0.7);
                const base64 = dataUrl.split(',')[1];
                const conf = parseFloat(document.getElementById('camera-conf-slider').value);

                websocket.send(JSON.stringify({
                    frame: base64,
                    conf: conf,
                    iou: 0.45,
                }));
            }, 150); // ~6-7 FPS 发送
        };

        websocket.onmessage = (event) => {
            const data = JSON.parse(event.data);
            if (data.error) {
                console.error('检测错误:', data.error);
                return;
            }

            // 显示结果图片
            if (data.result_image) {
                document.getElementById('camera-result').src =
                    'data:image/jpeg;base64,' + data.result_image;
            }

            // 更新状态
            document.getElementById('camera-det-count').textContent = data.num_detections || 0;
            document.getElementById('camera-fps').textContent = data.fps || 0;

            // 更新检测列表
            if (data.detections) {
                renderDetections(data.detections, 'camera-detections-list');
            }
        };

        websocket.onerror = (err) => {
            console.error('WebSocket 错误:', err);
        };

        websocket.onclose = () => {
            console.log('WebSocket 已断开');
        };

    } catch (e) {
        alert('无法访问摄像头: ' + e.message);
        console.error(e);
    }
}

function stopCamera() {
    cameraActive = false;

    if (sendInterval) {
        clearInterval(sendInterval);
        sendInterval = null;
    }

    if (websocket) {
        websocket.close();
        websocket = null;
    }

    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
    }

    document.getElementById('camera-video').classList.add('hidden');
    document.getElementById('camera-result').classList.add('hidden');
    document.getElementById('camera-placeholder').classList.remove('hidden');

    document.getElementById('camera-start-btn').classList.remove('hidden');
    document.getElementById('camera-stop-btn').classList.add('hidden');

    document.getElementById('camera-det-count').textContent = '0';
    document.getElementById('camera-fps').textContent = '0';
    document.getElementById('camera-detections-list').innerHTML =
        '<p class="text-gray-400 text-sm text-center py-4">等待检测...</p>';
}

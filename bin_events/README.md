# Bin Events - 入桶事件检测系统

C&D Skip监控的完整入桶事件检测和计数系统，基于YOLO v11检测、ByteTrack跟踪和智能事件检测。

## 🎯 功能特性

- **🔍 智能检测**: 基于YOLO v11的7类材料检测 (bin, cardboard, paperwrap, plasterboard, plastic, steel, timber)
- **📍 ROI支持**: 灵活的多边形感兴趣区域定义和可视化标注
- **🎯 精确跟踪**: ByteTrack高性能多目标跟踪
- **🧠 智能事件检测**: 状态机驱动的入桶事件检测，包含方向检查、时间一致性验证和冷却机制
- **📊 实时可视化**: 丰富的实时显示，包括跟踪轨迹、ROI区域、事件闪烁和库存统计
- **💾 完整记录**: 事件日志、视频输出和事件片段保存
- **⚡ 高性能**: 优化的推理管道，支持GPU加速

## 📁 项目结构

```
bin_events/
├── __init__.py         # 包初始化
├── config.yaml         # 主配置文件
├── requirements.txt    # 依赖列表
├── schemas.py          # Pydantic数据模型
├── roi.py             # ROI管理和交互式标注
├── tracker.py          # 跟踪算法封装
├── events.py           # 事件检测引擎
├── viz.py             # 可视化和视频输出
├── infer.py           # 主推理模块和CLI
├── tests/             # 单元测试
└── README.md          # 文档
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备ROI区域

```bash
# 从图像创建ROI (交互式标注)
python -m bin_events.roi your_image.jpg
```

### 3. 运行检测

```bash
# 基本用法
python -m bin_events.infer \\
    --source demo.mp4 \\
    --weights ../yolo_training/results/yolo11_segmentation/weights/best.pt \\
    --roi roi.json \\
    --out output.mp4 \\
    --events events.jsonl \\
    --show

# 摄像头实时检测
python -m bin_events.infer \\
    --source 0 \\
    --weights best.pt \\
    --roi roi.json \\
    --show

# RTSP流检测
python -m bin_events.infer \\
    --source rtsp://camera_ip:554/stream \\
    --weights best.pt \\
    --roi roi.json \\
    --out live_output.mp4
```

## ⚙️ 配置参数

### 检测器配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `conf` | 0.25 | 置信度阈值 |
| `imgsz` | 832 | 输入图像尺寸 |
| `weights` | best.pt | 模型权重路径 |
| `device` | auto | 设备选择 (auto/0/1/cpu) |

### 跟踪器配置  

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `type` | bytetrack | 跟踪算法类型 |
| `track_thresh` | 0.6 | 跟踪置信度阈值 |
| `track_buffer` | 30 | 跟踪缓冲帧数 |
| `match_thresh` | 0.8 | 匹配阈值 |

### 事件检测配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `n_consist` | 3 | 时间一致性要求帧数 |
| `m_window` | 5 | 时间窗口大小 |
| `cooldown_sec` | 2.0 | 冷却时间(秒) |
| `inside_tau_in` | 0.30 | 进入阈值(重叠比例) |
| `inside_tau_out` | 0.20 | 退出阈值(重叠比例) |
| `direction_check` | true | 启用方向检查 |

## 📊 事件检测逻辑

### 入桶事件触发条件

1. **状态转换**: 目标从ROI外部移动到内部
2. **边界穿越**: 确认实际穿越了ROI边界线
3. **方向检查**: 目标向ROI质心方向移动
4. **时间一致性**: 在时间窗口内满足最小帧数要求
5. **冷却机制**: 同一跟踪在冷却时间内不重复计数

### 事件数据格式

```json
{
  "t": 1726200000.123,
  "type": "enter",
  "track_id": 123,
  "cls": "plastic",
  "conf": 0.87,
  "bbox": [x1, y1, x2, y2],
  "cross_pt": [x, y],
  "frame": 456,
  "inventory": 17,
  "roi": "bin_roi"
}
```

## 🎮 交互式控制

运行时键盘控制：
- **Q**: 退出程序
- **E**: 手动清空库存
- **S**: 保存当前帧截图

## 🔧 高级用法

### 自定义配置

```yaml
# config.yaml
detector:
  conf: 0.3
  imgsz: 640
  
events:
  cooldown_sec: 1.5
  inside_tau_in: 0.25
  
viz:
  draw_roi: true
  track_history: 50
```

### ROI配置格式

```json
{
  "name": "bin_roi",
  "points": [[x1,y1], [x2,y2], [x3,y3], ...],
  "image_size": [width, height]
}
```

### 事件片段保存

```bash
python -m bin_events.infer \\
    --source video.mp4 \\
    --snippets snippets/ \\
    --weights best.pt \\
    --roi roi.json
```

## 📈 性能优化

### GPU加速
- 确保安装CUDA版本的PyTorch
- 使用 `--device 0` 指定GPU

### 批处理优化
- 较大的 `--imgsz` 提高精度但降低速度
- 调整 `track_buffer` 平衡精度和性能

### 内存优化
- 禁用事件片段保存节省存储空间
- 调整 `track_history` 控制轨迹长度

## 🧪 测试

```bash
# 运行单元测试
python -m pytest tests/

# 测试特定模块
python -m pytest tests/test_events.py
```

## 📋 依赖要求

### 核心依赖
- `ultralytics>=8.3.0` - YOLO v11检测
- `opencv-python>=4.5.0` - 图像处理
- `shapely>=2.0.0` - 几何计算
- `pydantic>=2.0.0` - 数据验证

### 可选依赖
- `bytetrack>=0.3.0` - 高性能跟踪
- `fastapi>=0.100.0` - REST API支持

## 🐛 故障排除

### 常见问题

1. **模型加载失败**
   ```bash
   # 检查权重文件路径
   ls -la path/to/your/weights.pt
   ```

2. **ROI加载失败**
   ```bash
   # 验证ROI文件格式
   python -c "import json; print(json.load(open('roi.json')))"
   ```

3. **摄像头无法打开**
   ```bash
   # 测试摄像头
   python -c "import cv2; cap=cv2.VideoCapture(0); print(cap.isOpened())"
   ```

4. **CUDA内存不足**
   - 减小 `--imgsz` 
   - 使用 `--device cpu`

### 性能问题

- **FPS过低**: 检查GPU使用率，降低输入分辨率
- **内存占用过高**: 减少跟踪历史长度和事件片段
- **检测精度低**: 增加输入尺寸，调整置信度阈值

## 🔮 扩展功能

### 深度信息集成 (预留接口)
```python
# events.py中的深度验证接口
def confirm_crossing_with_depth(self, depth_data):
    # 基于深度变化确认跨越事件
    pass
```

### REST API (可选)
```python
# 启用API模式
python -m bin_events.api --port 8000
```

## 📄 许可证

本项目基于MIT许可证开源。

## 🤝 贡献

欢迎提交Issues和Pull Requests来改进项目！

---

**版本**: 1.0.0  
**作者**: Sylvan  
**更新时间**: 2025-09-16

# 图像处理指南

## 🎯 系统概述

现在你的YOLO模型已经训练完成，系统可以：

1. **自动识别桶区域** - 使用训练好的模型检测桶(bin)
2. **检测材料** - 识别6种材料类别
3. **入桶事件检测** - 判断材料是否进入桶中
4. **批量处理** - 处理整个图像序列

## 📁 输入格式要求

### 图像格式
- **支持格式**: PNG, JPG, JPEG, BMP, TIFF
- **分辨率**: 建议与训练数据一致 (640x640或更高)
- **内容**: 包含桶和材料的场景

### 目录结构
```
your_images/
├── image_001.jpg    # 物品在桶外
├── image_002.jpg    # 物品在桶边
├── image_003.jpg    # 物品在桶内
├── image_004.jpg
└── ...
```

## 🚀 使用方法

### 1. 单张图像处理

```bash
# 自动生成ROI并处理
python process_images.py \
    --model ../yolo_training/results/yolo11_1000epochs/weights/best.pt \
    --input single_image.jpg \
    --output results

# 使用现有ROI
python process_images.py \
    --model ../yolo_training/results/yolo11_1000epochs/weights/best.pt \
    --input single_image.jpg \
    --roi existing_roi.json \
    --output results
```

### 2. 图像序列批量处理

```bash
# 处理整个目录
python process_images.py \
    --model ../yolo_training/results/yolo11_1000epochs/weights/best.pt \
    --input /path/to/your/images \
    --output results \
    --conf 0.5
```

### 3. 自动ROI生成

```bash
# 从单张图像生成ROI
python auto_roi.py \
    --model ../yolo_training/results/yolo11_1000epochs/weights/best.pt \
    --input your_image.jpg \
    --conf 0.5

# 批量生成ROI
python auto_roi.py \
    --model ../yolo_training/results/yolo11_1000epochs/weights/best.pt \
    --input /path/to/images \
    --batch \
    --output rois
```

## 📊 输出结果

### 1. 处理结果文件
```
results/
├── summary.json          # 汇总结果
├── analysis.json         # 序列分析
├── result_image_001.jpg  # 可视化结果
├── result_image_002.jpg
└── ...
```

### 2. 结果格式

**summary.json**:
```json
{
  "total_images": 10,
  "processed_images": 10,
  "total_inventory": 5,
  "results": [
    {
      "image_path": "image_001.jpg",
      "timestamp": 1726200000.123,
      "detections": [
        {
          "class_id": 0,
          "class_name": "bin",
          "confidence": 0.95,
          "bbox": [100, 100, 300, 400]
        },
        {
          "class_id": 1,
          "class_name": "cardboard",
          "confidence": 0.87,
          "bbox": [150, 200, 250, 300]
        }
      ],
      "events": [
        {
          "event_type": "enter",
          "track_id": 1,
          "class_name": "cardboard",
          "confidence": 0.87,
          "timestamp": 1726200000.123
        }
      ],
      "inventory_count": 1,
      "roi_info": {
        "source": "auto_generated",
        "path": "roi_temp_roi.json"
      }
    }
  ]
}
```

**analysis.json**:
```json
{
  "total_images": 10,
  "total_events": 5,
  "final_inventory": 5,
  "class_distribution": {
    "cardboard": 2,
    "plastic": 2,
    "steel": 1
  },
  "event_timeline": [
    {
      "image": "image_003.jpg",
      "timestamp": 1726200000.123,
      "class_name": "cardboard",
      "confidence": 0.87
    }
  ],
  "images_with_events": 5,
  "images_without_events": 5
}
```

## ⚙️ 参数说明

### 检测参数
- `--conf`: 置信度阈值 (默认: 0.5)
- `--model`: YOLO模型权重路径
- `--config`: 配置文件路径

### ROI参数
- `--roi`: 现有ROI文件路径
- `--no-auto-roi`: 禁用自动ROI生成
- `--expand`: ROI扩展比例 (默认: 0.1)

### 输出参数
- `--input`: 输入图像/目录
- `--output`: 输出目录 (默认: results)

## 🔍 检测类别

你的模型可以检测以下7个类别：

| ID | 类别名称 | 说明 |
|----|----------|------|
| 0 | bin | 垃圾桶 |
| 1 | cardboard | 纸板 |
| 2 | paperwrap | 纸包装 |
| 3 | plasterboard | 石膏板 |
| 4 | plastic | 塑料 |
| 5 | steel | 钢铁 |
| 6 | timber | 木材 |

## 🎯 入桶事件检测逻辑

系统会检测以下情况：

1. **桶外 → 桶内**: 材料从桶外移动到桶内
2. **边界穿越**: 确认实际穿越了桶的边界
3. **方向检查**: 材料向桶的质心方向移动
4. **时间一致性**: 在连续帧中保持稳定状态
5. **冷却机制**: 避免重复计数

## 🛠️ 故障排除

### 常见问题

1. **未检测到桶**
   - 降低置信度阈值: `--conf 0.3`
   - 检查图像质量和桶的可见性
   - 确保桶在训练数据中标注正确

2. **ROI生成失败**
   - 检查模型是否正确加载
   - 确认图像中包含桶
   - 尝试不同的扩展比例

3. **检测精度低**
   - 提高置信度阈值: `--conf 0.7`
   - 检查图像分辨率
   - 确认模型训练质量

### 性能优化

- 使用GPU加速 (自动检测)
- 调整图像尺寸以平衡速度和精度
- 批量处理时使用SSD存储

## 📈 下一步

1. **准备你的图像序列**
2. **运行批量处理**
3. **分析结果和调整参数**
4. **集成到实际应用中**

---

**准备好开始了吗？** 将你的图像放在一个目录中，然后运行处理命令！

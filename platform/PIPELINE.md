# Construction Waste Monitor - Core Pipeline

## 🎯 Main Processing Pipelines

### **Pipeline 1: Dataset Batch Processing**

```
Input Directory (604 images)
    │
    ├─→ [Initialization Phase]
    │   ├─→ Load YOLO Model (last.pt)
    │   ├─→ Load Volume Model (best_strong_training.pth)
    │   ├─→ Load Baseline Image (frame_000009.png)
    │   └─→ Initialize Core Modules (Tracker, ROI, Counter, Volume, Visualizer)
    │
    ├─→ [Processing Loop] For each frame:
    │   │
    │   ├─→ 1. YOLO Detection
    │   │   └─→ Output: {boxes, masks, classes, confidences}
    │   │
    │   ├─→ 2. ROI Update
    │   │   └─→ Extract bin region mask
    │   │
    │   ├─→ 3. Object Tracking
    │   │   ├─→ Distance Matching (max_distance=50)
    │   │   ├─→ IoU Matching (iou_threshold=0.3)
    │   │   ├─→ Duplicate Detection (prevent duplicate counting)
    │   │   └─→ Output: Tracked object list
    │   │
    │   ├─→ 4. Bin Entry Detection
    │   │   ├─→ ROI Overlap Detection (overlap_threshold=0.1)
    │   │   ├─→ Center Point Verification
    │   │   ├─→ Dwell Time Verification (min_roi_frames=3)
    │   │   ├─→ Cooldown Check (cooldown_frames=30)
    │   │   └─→ Output: New count
    │   │
    │   ├─→ 5. Volume Estimation
    │   │   ├─→ Deep Learning Inference (448×448 input)
    │   │   ├─→ Relative Volume Calculation
    │   │   └─→ Output: Current volume, fill rate
    │   │
    │   ├─→ 6. Visualization
    │   │   ├─→ Draw detection boxes
    │   │   ├─→ Draw ROI region
    │   │   ├─→ Draw trajectory lines
    │   │   ├─→ Draw statistical information
    │   │   └─→ Save visualized frame
    │   │
    │   └─→ 7. UI Update
    │       ├─→ Update image display
    │       ├─→ Update statistical information
    │       └─→ Update progress bar
    │
    └─→ [Output Phase]
        ├─→ Generate analysis video (analysis_video.mp4)
        ├─→ Generate statistical chart (statistics_chart.png)
        ├─→ Save JSON results (complete_results.json)
        └─→ Save summary report (summary_report.txt)
```

### **Pipeline 2: Real-time Camera Processing**

```
Camera Input (Real-time Stream)
    │
    ├─→ [Initialization Phase]
    │   ├─→ Open camera (camera_index=0)
    │   ├─→ Set resolution (1280×720)
    │   ├─→ Set FPS (30)
    │   └─→ Initialize core modules
    │
    └─→ [Real-time Processing Loop]
        │
        ├─→ Read one frame
        │
        ├─→ [Same processing steps 1-6]
        │
        ├─→ Real-time display results
        │
        └─→ Wait for stop signal
```

## 🔑 Key Parameter Configuration

### **Tracking Parameters (Fully Consistent with Mix)**
```yaml
max_distance: 50          # Maximum matching distance (pixels)
iou_threshold: 0.3        # IoU matching threshold
disappear_frames: 5       # Disappearance judgment frames
use_iou_matching: true    # Enable IoU matching
```

### **Duplicate Detection Parameters**
```python
# Distance threshold: max_distance * 2.0 = 100 pixels
# IoU threshold: iou_threshold * 0.3 = 0.09
# Time window: 10 frames
```

### **Counting Parameters**
```yaml
overlap_threshold: 0.1    # ROI overlap ratio threshold (10%)
use_center_point: true    # Enable center point verification
min_roi_frames: 3         # Minimum dwell frames (brick/wood/cardboard)
min_roi_frames: 1         # Minimum dwell frames (bottle/pipe/plastic bag)
cooldown_frames: 30       # Cooldown period (prevent duplicate counting)
```

### **Volume Estimation Parameters**
```yaml
input_size: 448           # Model input size
max_volume: 100.0         # Maximum capacity (L)
baseline_volume: 1.04     # Empty bin baseline volume (L)
```

## 📊 Output Results Structure

```
output_directory/
├── visualized_frames/
│   ├── frame_000001.png
│   ├── frame_000002.png
│   └── ... (604 visualized frames)
│
├── analysis_video.mp4        # Complete analysis video (10fps)
├── statistics_chart.png      # Statistical chart
├── summary_report.txt        # Summary report
│
└── complete_results.json     # Complete results
    ├── processing_summary
    │   ├── total_frames: 604
    │   └── processed_frames: 604
    │
    └── statistics
        ├── counting
        │   ├── total_objects: 40
        │   └── class_distribution
        │       ├── brick: 11
        │       ├── cardboard: 10
        │       ├── bottle: 7
        │       ├── wood: 6
        │       ├── plastic bag: 4
        │       └── pipe: 2
        │
        └── volume
            ├── current_volume: 134.75L
            ├── baseline_volume: 1.04L
            └── fill_percentage: 133.7%
```

## 🎯 Consistency Guarantee with Mix System

### **1. Core Algorithm Consistency**
- Direct import of MIx core modules
- Same processing flow
- Same parameter configuration

### **2. Data Structure Consistency**
- Same DetectedObject format
- Same tracking result format
- Same output JSON format

### **3. Performance Consistency**
- Same deduplication logic
- Same counting judgment
- Same visualization generation

## ⚡ Performance Metrics

- **Processing Speed**: ~0.2 seconds/frame (604 frames ≈ 120 seconds)
- **Accuracy**: Consistent with Mix system (40±2 objects)
- **Memory Usage**: ~2GB (model loading + processing)
- **CPU Usage**: Medium (without GPU)
- **GPU Acceleration**: CUDA support (optional)

## 🔧 Troubleshooting

### **Issue 1: Inaccurate Counting**
- Check max_distance parameter (should be 50)
- Check iou_threshold parameter (should be 0.3)
- Check disappear_frames parameter (should be 5)

### **Issue 2: Slow Performance**
- Enable GPU acceleration (device: cuda)
- Reduce visualization resolution
- Decrease volume estimation frequency

### **Issue 3: Insufficient Memory**
- Reduce batch_size
- Disable real-time visualization
- Use smaller model input size (224)

---

**Pipeline Version**: v1.0.0  
**Test Dataset**: 604sequence  
**Test Results**: ✅ Passed (40 objects, consistent with Mix)

